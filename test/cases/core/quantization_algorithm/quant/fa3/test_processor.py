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

import unittest
from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.quantization_schema import (
    FP8FakeQuantActivationPerHead,
    FakeQuantActivationPerBlock,
    HIF4FakeQuantActivationPerBlock,
    FakeQuantActivationPerToken,
    HIF8FakeQuantActivationPerHead,
    HIF8FakeQuantActivationPerTensor,
    INT8FakeQuantActivationPerChannel,
)
from msmodelslim.core.quantization_algorithm.quant.fa3 import (
    FA3QuantProcessor,
    FA3QuantProcessorConfig,
    FA3QuantAdapterInterface,
    FA3QuantPlaceHolder,
)
from msmodelslim.core.quantization_algorithm.quant.fa3.processor import FA3AttentionDetails, _FA3PerHeadObserver
from msmodelslim.utils.exception import UnsupportedError, SpecError, SchemaValidateError
from msmodelslim.core.quantizer.base import QConfig
from msmodelslim.core.quantization_schema.qal.qbase import QDType, QScope
from msmodelslim.core.quantization_schema.qal import QParam, QScheme


# ---------------------------------------------------------------------------
# 辅助工厂函数
# ---------------------------------------------------------------------------
def create_qconfig(dtype, scope, symmetric=True, method="minmax"):
    """创建合法的 QConfig 对象"""
    return QConfig(dtype=dtype, scope=scope, symmetric=symmetric, method=method)


def create_branch_qconfig_dict():
    """创建 FA3AttentionDetails 所需的字典"""
    return {
        "fa_q": {"dtype": "int8", "scope": "per_head", "symmetric": True, "method": "minmax"},
        "fa_k": {"dtype": "fp8_e4m3", "scope": "per_head", "symmetric": True, "method": "minmax"},
    }


def create_processor_config(include=None, exclude=None, qconfig=None, details=None):
    """直接构造 FA3QuantProcessorConfig 实例，补充必要字段"""
    kwargs = {
        "type": "fa3_quant",
        "include": include if include is not None else ["*"],
        "exclude": exclude if exclude is not None else [],
    }
    if qconfig is not None:
        kwargs["qconfig"] = qconfig
    if details is not None:
        kwargs["details"] = details
    return FA3QuantProcessorConfig(**kwargs)


def create_mock_adapter():
    """创建模拟适配器"""
    adapter = Mock(spec=FA3QuantAdapterInterface)
    adapter.inject_fa3_placeholders = Mock()
    return adapter


def create_simple_model():
    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(64, 64)
            self.block = None
            self.layer = None

        def forward(self, x):
            return self.linear(x)

    return SimpleModel()


# ---------------------------------------------------------------------------
# 配置测试类
# ---------------------------------------------------------------------------
class TestFA3QuantProcessorConfig(unittest.TestCase):
    """测试 FA3QuantProcessorConfig 的构造和默认行为"""

    def test_qconfig_default_to_INT8_per_head_when_qconfig_not_provided(self):
        """未提供 qconfig 时，默认生成 INT8 per‑head 对称 QConfig"""
        config = create_processor_config()
        self.assertIsInstance(config.qconfig, QConfig)
        self.assertIsNone(config.details)
        self.assertEqual(config.qconfig.dtype, QDType.INT8)
        self.assertEqual(config.qconfig.scope, QScope.PER_HEAD)
        self.assertTrue(config.qconfig.symmetric)

    def test_qconfig_stores_instance_when_qconfig_instance_given(self):
        """传入 QConfig 实例时，正确保存该实例"""
        qconfig = create_qconfig(QDType.FP8_E4M3, QScope.PER_HEAD, symmetric=True)
        config = create_processor_config(qconfig=qconfig)
        self.assertIsInstance(config.qconfig, QConfig)
        self.assertIsNone(config.details)
        self.assertEqual(config.qconfig.dtype, QDType.FP8_E4M3)

    def test_details_stores_attention_details_when_branch_dict_given(self):
        """传入 details 字典时，转换为 FA3AttentionDetails，qconfig 为 None"""
        details_dict = create_branch_qconfig_dict()
        config = create_processor_config(details=details_dict)
        self.assertIsInstance(config.details, FA3AttentionDetails)
        self.assertIsNone(config.qconfig)
        details = config.details
        self.assertIsNotNone(details.fa_q)  # pylint: disable=no-member
        self.assertIsNotNone(details.fa_k)  # pylint: disable=no-member
        self.assertIsNone(details.fa_v)  # pylint: disable=no-member

    def test_mutual_exclusivity_raises_when_both_qconfig_and_details_provided(self):
        """同时提供 qconfig 和 details 时应抛出 SchemaValidateError"""
        qconfig = create_qconfig(QDType.INT8, QScope.PER_HEAD)
        details = create_branch_qconfig_dict()
        with self.assertRaises(SchemaValidateError) as ctx:
            create_processor_config(qconfig=qconfig, details=details)
        self.assertIn("only one of the qconfig and details", str(ctx.exception))

    def test_type_equals_fa3_quant_when_created(self):
        """type 字段固定为 'fa3_quant'"""
        config = create_processor_config()
        self.assertEqual(config.type, "fa3_quant")

    def test_include_exclude_stored_when_provided(self):
        """提供 include/exclude 列表时，正确保存"""
        config = create_processor_config(include=["layer1"], exclude=["layer2"])
        self.assertEqual(config.include, ["layer1"])
        self.assertEqual(config.exclude, ["layer2"])


# ---------------------------------------------------------------------------
# 处理器测试类
# ---------------------------------------------------------------------------
class TestFA3QuantProcessor(unittest.TestCase):
    """测试 FA3QuantProcessor 的初始化、属性和 pre/postprocess 方法"""

    def setUp(self):
        self.adapter = create_mock_adapter()
        self.simple_model = create_simple_model()
        # 禁用 breakpoint 避免源码中遗留的调试断点干扰测试
        self._breakpoint_patcher = patch('builtins.breakpoint', lambda *args, **kwargs: None)
        self._breakpoint_patcher.start()

    def tearDown(self):
        self._breakpoint_patcher.stop()

    # ---------- 初始化（正常/异常） ----------
    def test_init_stores_config_and_adapter_when_valid(self):
        config = create_processor_config()
        processor = FA3QuantProcessor(self.simple_model, config, self.adapter)
        self.assertEqual(processor.config, config)
        self.assertEqual(processor.adapter, self.adapter)
        self.assertIsNotNone(processor.include)
        self.assertIsNotNone(processor.exclude)

    def test_init_raises_UnsupportedError_when_adapter_is_None(self):
        config = create_processor_config()
        with self.assertRaises(UnsupportedError):
            FA3QuantProcessor(self.simple_model, config, adapter=None)

    def test_init_raises_UnsupportedError_when_adapter_not_interface(self):
        config = create_processor_config()
        with self.assertRaises(UnsupportedError):
            FA3QuantProcessor(self.simple_model, config, adapter=Mock())

    # ---------- 属性方法 ----------
    def test_is_data_free_returns_False_when_per_head_qconfig(self):
        config = create_processor_config()
        processor = FA3QuantProcessor(self.simple_model, config, self.adapter)
        self.assertFalse(processor.is_data_free())

    def test_is_data_free_returns_True_when_per_token_qconfig(self):
        config = create_processor_config(qconfig=create_qconfig(QDType.INT8, QScope.PER_TOKEN))
        processor = FA3QuantProcessor(self.simple_model, config, self.adapter)
        self.assertTrue(processor.is_data_free())

    def test_is_data_free_returns_False_when_details_per_head(self):
        details = {
            "fa_q": create_qconfig(QDType.INT8, QScope.PER_HEAD).model_dump(),
            "fa_k": create_qconfig(QDType.FP8_E4M3, QScope.PER_HEAD).model_dump(),
        }
        config = create_processor_config(details=details)
        processor = FA3QuantProcessor(self.simple_model, config, self.adapter)
        self.assertFalse(processor.is_data_free())

    def test_is_data_free_returns_True_when_details_per_token(self):
        details = {
            "fa_q": create_qconfig(QDType.INT8, QScope.PER_TOKEN).model_dump(),
            "fa_v": create_qconfig(QDType.FP8_E4M3, QScope.PER_TOKEN).model_dump(),
        }
        config = create_processor_config(details=details)
        processor = FA3QuantProcessor(self.simple_model, config, self.adapter)
        self.assertTrue(processor.is_data_free())

    def test_support_distributed_returns_True_always(self):
        config = create_processor_config()
        processor = FA3QuantProcessor(self.simple_model, config, self.adapter)
        self.assertTrue(processor.support_distributed())

    # ---------- preprocess ----------
    @patch("msmodelslim.core.quantization_algorithm.quant.fa3.processor.dist.is_initialized", return_value=False)
    def test_preprocess_calls_adapter_and_replaces_placeholder_when_dist_not_init(self, mock_dist):
        config = create_processor_config(include=["block.fa_q"])
        model = create_simple_model()
        block = nn.Module()
        block.fa_q = FA3QuantPlaceHolder(ratio=0.9)
        model.block = block

        processor = FA3QuantProcessor(model, config, self.adapter)
        request = BatchProcessRequest(name="block", module=block, datas=None, outputs=None)
        self.adapter.inject_fa3_placeholders.side_effect = None

        processor.preprocess(request)

        self.adapter.inject_fa3_placeholders.assert_called_once()
        call_args = self.adapter.inject_fa3_placeholders.call_args[0]
        self.assertEqual(call_args[0], "block")
        self.assertIs(call_args[1], block)
        should_inject = call_args[2]
        self.assertTrue(should_inject("block.fa_q"))
        self.assertFalse(should_inject("block.other"))
        self.assertIsInstance(block.fa_q, _FA3PerHeadObserver)

    @patch("msmodelslim.core.quantization_algorithm.quant.fa3.processor.dist.is_initialized", return_value=False)
    def test_preprocess_logs_warning_when_adapter_raises(self, mock_dist):
        self.adapter.inject_fa3_placeholders.side_effect = RuntimeError("mock error")
        config = create_processor_config()
        model = create_simple_model()
        block = nn.Module()
        model.block = block
        processor = FA3QuantProcessor(model, config, self.adapter)

        request = BatchProcessRequest(name="block", module=block, datas=None, outputs=None)

        with self.assertLogs('msmodelslim.core.quantization_algorithm.fa3_quant', level='WARNING') as log:
            processor.preprocess(request)
        self.assertTrue(any("mock error" in msg for msg in log.output))

    # ---------- postprocess ----------
    def _prepare_postprocess_model(self, scope=QScope.PER_HEAD, collect_data=True, qconfig=None, details=None):
        """构建一个包含 observer 子模块的模型，并返回 processor 和相关对象。"""
        model = create_simple_model()
        config_kwargs = {"include": ["layer.fa_q"]}
        if qconfig is not None:
            config_kwargs["qconfig"] = qconfig
        if details is not None:
            config_kwargs["details"] = details
        config = create_processor_config(**config_kwargs)

        processor = FA3QuantProcessor(model, config, self.adapter)

        layer = nn.Module()
        observer = _FA3PerHeadObserver(ratio=1.0, name="layer.fa_q")
        layer.fa_q = observer
        model.layer = layer

        if collect_data:
            observer(torch.randn(2, 4, 10, 16))

        request = BatchProcessRequest(name="layer", module=layer, datas=None, outputs=None)
        return processor, request, layer, observer

    @patch("msmodelslim.core.quantization_algorithm.quant.fa3.processor.calculate_qparam")
    @patch("msmodelslim.core.quantization_schema.FP8FakeQuantActivationPerHead")
    def test_postprocess_replaces_observer_with_per_head_IR_when_calibrated(self, mock_activation, mock_calc):
        processor, request, layer, observer = self._prepare_postprocess_model(
            scope=QScope.PER_HEAD, qconfig=create_qconfig(QDType.INT8, QScope.PER_HEAD)
        )

        fake_qparam = QParam(
            scheme=QScheme(scope=QScope.PER_HEAD, dtype=QDType.FP8_E4M3, symmetric=True), ext={"scale": torch.rand(4)}
        )
        mock_calc.return_value = fake_qparam
        real_ir = FP8FakeQuantActivationPerHead(fake_qparam)
        mock_activation.create.return_value = real_ir

        processor.postprocess(request)

        mock_calc.assert_called_once()
        _, kwargs = mock_calc.call_args
        self.assertTrue(torch.equal(kwargs["min_val"], observer.min_val.squeeze()))
        self.assertTrue(torch.equal(kwargs["max_val"], observer.max_val.squeeze()))
        self.assertEqual(kwargs["q_dtype"], QDType.INT8)

        self.assertIsInstance(layer.fa_q, FP8FakeQuantActivationPerHead)

        test_input = torch.randn(2, 4, 10, 16)
        with torch.no_grad():
            output = layer.fa_q(test_input)
        self.assertEqual(output.shape, test_input.shape)

    def test_postprocess_raises_SpecError_when_no_calibration_data(self):
        processor, request, _, _ = self._prepare_postprocess_model(
            scope=QScope.PER_HEAD, qconfig=create_qconfig(QDType.INT8, QScope.PER_HEAD), collect_data=False
        )
        with self.assertRaises(SpecError) as ctx:
            processor.postprocess(request)
        self.assertIn("no any update_stats", str(ctx.exception))

    @patch("msmodelslim.core.quantization_schema.auto.AutoFakeQuantActivation.create")
    def test_postprocess_replaces_observer_with_per_token_IR_when_per_token_qconfig(self, mock_create):
        model = create_simple_model()
        config = create_processor_config(
            include=["layer.fa_q"], qconfig=create_qconfig(QDType.FP8_E4M3, QScope.PER_TOKEN, symmetric=True)
        )
        processor = FA3QuantProcessor(model, config, self.adapter)

        layer = nn.Module()
        layer.fa_q = _FA3PerHeadObserver(ratio=1.0)
        model.layer = layer

        request = BatchProcessRequest(name="layer", module=layer, datas=None, outputs=None)

        fake_qparam = QParam(scheme=QScheme(scope=QScope.PER_TOKEN, dtype=QDType.FP8_E4M3, symmetric=True))
        real_ir = FakeQuantActivationPerToken(fake_qparam)
        mock_create.return_value = real_ir

        processor.postprocess(request)
        mock_create.assert_called_once()
        self.assertIs(layer.fa_q, real_ir)

    @patch("msmodelslim.core.quantization_schema.auto.AutoFakeQuantActivation.create")
    def test_postprocess_replaces_observer_with_hif4_per_block_IR_when_hif4_qconfig(self, mock_create):
        model = create_simple_model()
        config = create_processor_config(
            include=["layer.fa_q"], qconfig=create_qconfig(QDType.HiF4, QScope.PER_BLOCK, symmetric=True)
        )
        processor = FA3QuantProcessor(model, config, self.adapter)

        layer = nn.Module()
        layer.fa_q = _FA3PerHeadObserver(ratio=1.0)
        model.layer = layer

        request = BatchProcessRequest(name="layer", module=layer, datas=None, outputs=None)

        qparam = QParam(scheme=QScheme(scope=QScope.PER_BLOCK, dtype=QDType.HiF4, symmetric=True))
        real_ir = HIF4FakeQuantActivationPerBlock(qparam)
        mock_create.return_value = real_ir

        processor.postprocess(request)
        mock_create.assert_called_once()
        self.assertIs(layer.fa_q, real_ir)

    def test_is_data_free_returns_True_when_hif4_per_block(self):
        config = create_processor_config(qconfig=create_qconfig(QDType.HiF4, QScope.PER_BLOCK))
        processor = FA3QuantProcessor(self.simple_model, config, self.adapter)
        self.assertTrue(processor.is_data_free())

    def test_postprocess_raises_UnsupportedError_when_unsupported_scope(self):
        model = create_simple_model()
        config = create_processor_config(
            include=["layer.fa_q"], qconfig=create_qconfig(QDType.INT8, QScope.PER_GROUP, symmetric=True)
        )
        processor = FA3QuantProcessor(model, config, self.adapter)

        layer = nn.Module()
        observer = _FA3PerHeadObserver(ratio=1.0)
        layer.fa_q = observer
        model.layer = layer
        observer(torch.randn(2, 4, 10, 16))

        request = BatchProcessRequest(name="layer", module=layer, datas=None, outputs=None)
        with self.assertRaises(UnsupportedError):
            processor.postprocess(request)

    def test_postprocess_clears_dist_helper_after_execution(self):
        processor, request, _, _ = self._prepare_postprocess_model(qconfig=create_qconfig(QDType.INT8, QScope.PER_HEAD))
        processor.dist_helper = Mock()
        processor.postprocess(request)
        self.assertIsNone(processor.dist_helper)

    # ---------- details 分支的 postprocess 测试 ----------
    @patch("msmodelslim.core.quantization_algorithm.quant.fa3.processor.calculate_qparam")
    @patch("msmodelslim.core.quantization_schema.FP8FakeQuantActivationPerHead")
    def test_postprocess_uses_details_branch_qconfig_when_details_configured(self, mock_activation, mock_calc):
        """details 模式下，postprocess 根据分支名提取对应的 QConfig 进行处理"""
        details_dict = {
            "fa_q": create_qconfig(QDType.INT8, QScope.PER_HEAD).model_dump(),
            "fa_k": create_qconfig(QDType.FP8_E4M3, QScope.PER_HEAD).model_dump(),
        }
        processor, request, layer, observer = self._prepare_postprocess_model(details=details_dict, collect_data=True)

        fake_qparam = QParam(
            scheme=QScheme(scope=QScope.PER_HEAD, dtype=QDType.FP8_E4M3, symmetric=True), ext={"scale": torch.rand(4)}
        )
        mock_calc.return_value = fake_qparam
        real_ir = FP8FakeQuantActivationPerHead(fake_qparam)
        mock_activation.create.return_value = real_ir

        processor.postprocess(request)

        # 因为分支名称是 'fa_q'，所以使用的应该是 details 中的 fa_q 配置
        mock_calc.assert_called_once()
        _, kwargs = mock_calc.call_args
        self.assertEqual(kwargs["q_dtype"], QDType.INT8)  # fa_q 配置的 dtype 是 INT8
        self.assertIsInstance(layer.fa_q, FP8FakeQuantActivationPerHead)

    def test_postprocess_skips_module_when_qconfig_is_none_in_details(self):
        """当 details 中对应分支的 qconfig 为 None 时，postprocess 应跳过该模块并记录 debug"""
        with patch("msmodelslim.core.quantization_algorithm.quant.fa3.processor.get_logger") as mock_get_logger:
            mock_logger = Mock()
            mock_get_logger.return_value = mock_logger

            # 只配置 fa_q，fa_k 保持 None（模拟不存在的分支）
            details = FA3AttentionDetails(fa_q=create_qconfig(QDType.INT8, QScope.PER_HEAD))
            config = create_processor_config(include=["layer.fa_q", "layer.fa_k"], details=details)
            model = create_simple_model()
            processor = FA3QuantProcessor(model, config, self.adapter)

            layer = nn.Module()
            observer_q = _FA3PerHeadObserver(ratio=1.0, name="layer.fa_q")
            observer_k = _FA3PerHeadObserver(ratio=1.0, name="layer.fa_k")
            layer.fa_q = observer_q
            layer.fa_k = observer_k
            model.layer = layer

            # 为两个 observer 提供校准数据，确保均可进入 postprocess 判断
            observer_q(torch.randn(2, 4, 10, 16))
            observer_k(torch.randn(2, 4, 10, 16))

            request = BatchProcessRequest(name="layer", module=layer, datas=None, outputs=None)

            with (
                patch.object(processor, '_process_per_head') as mock_per_head,
                patch.object(processor, '_process_per_token') as mock_per_token,
            ):
                processor.postprocess(request)

            # fa_q 应该被处理（对应的 qconfig 存在）
            mock_per_head.assert_called_once()
            args, _ = mock_per_head.call_args
            self.assertEqual(args[1], "layer.fa_q")
            mock_per_token.assert_not_called()

            # fa_k 应该被跳过，并记录 debug 日志
            debug_calls = [
                c for c in mock_logger.debug.call_args_list if "layer.fa_k" in str(c) and "skipping" in str(c)
            ]
            self.assertTrue(len(debug_calls) > 0, "Debug log for skipping layer.fa_k not found")

    @patch("msmodelslim.core.quantization_algorithm.quant.fa3.processor.dist.is_initialized", return_value=False)
    def test_preprocess_replaces_placeholder_with_per_channel_observer_when_scope_per_channel(self, mock_dist):
        from msmodelslim.core.quantization_algorithm.quant.fa3.processor import _FA3PerChannelObserver

        details = {
            "fa_q": create_qconfig(QDType.MXFP8, QScope.PER_BLOCK).model_dump(),
            "fa_v": create_qconfig(QDType.MXFP8, QScope.PER_CHANNEL).model_dump(),
        }
        config = create_processor_config(include=["block.fa_v"], details=details)
        model = create_simple_model()
        block = nn.Module()
        block.fa_v = FA3QuantPlaceHolder(ratio=1.0)
        model.block = block
        processor = FA3QuantProcessor(model, config, self.adapter)
        request = BatchProcessRequest(name="block", module=block, datas=None, outputs=None)
        processor.preprocess(request)
        self.assertIsInstance(block.fa_v, _FA3PerChannelObserver)

    @patch("msmodelslim.core.quantization_algorithm.quant.fa3.processor.dist.is_initialized", return_value=False)
    def test_preprocess_keeps_placeholder_when_scope_per_block(self, mock_dist):
        """PER_BLOCK 动态分支免校准：preprocess 不应替换为 per-head observer。"""
        details = {
            "fa_q": create_qconfig(QDType.MXFP8, QScope.PER_BLOCK).model_dump(),
        }
        config = create_processor_config(include=["block.fa_q"], details=details)
        model = create_simple_model()
        block = nn.Module()
        block.fa_q = FA3QuantPlaceHolder(ratio=0.9999)
        model.block = block
        processor = FA3QuantProcessor(model, config, self.adapter)
        request = BatchProcessRequest(name="block", module=block, datas=None, outputs=None)
        processor.preprocess(request)
        # 动态分支：保留占位符（纯透传），避免校准阶段触发 recall_window 等无谓统计
        self.assertIsInstance(block.fa_q, FA3QuantPlaceHolder)

    @patch("msmodelslim.core.quantization_schema.auto.AutoFakeQuantActivation.create")
    def test_postprocess_replaces_placeholder_with_dynamic_ir_when_per_block_qconfig(self, mock_create):
        """动态占位符（preprocess 未替换）在 postprocess 时替换为 per-block 动态 IR。"""
        details = {
            "fa_q": create_qconfig(QDType.MXFP8, QScope.PER_BLOCK).model_dump(),
        }
        model = create_simple_model()
        config = create_processor_config(include=["layer.fa_q"], details=details)
        processor = FA3QuantProcessor(model, config, self.adapter)

        layer = nn.Module()
        layer.fa_q = FA3QuantPlaceHolder(ratio=0.9999)
        model.layer = layer

        fake_qparam = QParam(scheme=QScheme(scope=QScope.PER_BLOCK, dtype=QDType.MXFP8, symmetric=True))
        real_ir = FakeQuantActivationPerBlock(fake_qparam)
        mock_create.return_value = real_ir

        request = BatchProcessRequest(name="layer", module=layer, datas=None, outputs=None)
        processor.postprocess(request)
        mock_create.assert_called_once()
        self.assertIs(layer.fa_q, real_ir)

    def test_is_data_free_returns_False_when_mixed_per_block_and_per_channel(self):
        details = {
            "fa_q": create_qconfig(QDType.MXFP8, QScope.PER_BLOCK).model_dump(),
            "fa_v": create_qconfig(QDType.MXFP8, QScope.PER_CHANNEL).model_dump(),
        }
        config = create_processor_config(details=details)
        processor = FA3QuantProcessor(self.simple_model, config, self.adapter)
        self.assertFalse(processor.is_data_free())

    def test_postprocess_replaces_observer_with_mxfp8_ir_when_per_channel_calibrated(self):
        from msmodelslim.core.quantization_algorithm.quant.fa3.processor import _FA3PerChannelObserver
        from msmodelslim.core.quantization_schema.activation import MXFP8FakeQuantActivationPerChannel

        details = {
            "fa_v": create_qconfig(QDType.MXFP8, QScope.PER_CHANNEL).model_dump(),
        }
        model = create_simple_model()
        config = create_processor_config(include=["layer.fa_v"], details=details)
        processor = FA3QuantProcessor(model, config, self.adapter)

        layer = nn.Module()
        observer = _FA3PerChannelObserver(name="layer.fa_v")
        layer.fa_v = observer
        model.layer = layer
        observer(torch.randn(2, 4, 10, 16))  # 通道 = H*D = 4*16 = 64

        request = BatchProcessRequest(name="layer", module=layer, datas=None, outputs=None)
        processor.postprocess(request)
        self.assertIsInstance(layer.fa_v, MXFP8FakeQuantActivationPerChannel)
        self.assertEqual(tuple(layer.fa_v.input_scale.shape), (64,))
        out = layer.fa_v(torch.randn(1, 4, 3, 16))
        self.assertEqual(out.shape, (1, 4, 3, 16))

    def test_postprocess_uses_branch_channel_ranges_when_query_has_more_heads_than_kv(self):
        """场景：Q 头数多于 K/V，三个分支的范围不同。预期：分别使用各自的头和特征尺度。"""
        model = self.simple_model
        model.layer = nn.Module()
        ranges = {
            "fa_q": torch.tensor([[7.0, 14.0], [28.0, 56.0]]),
            "fa_k": torch.tensor([[56.0, 7.0]]),
            "fa_v": torch.tensor([[14.0, 28.0]]),
        }
        for branch in ranges:
            model.layer.add_module(branch, FA3QuantPlaceHolder())
        config = create_processor_config(qconfig=create_qconfig(QDType.HiF4, QScope.PER_CHANNEL))
        processor = FA3QuantProcessor(model, config, self.adapter)
        request = BatchProcessRequest(name="layer", module=model.layer)
        processor.preprocess(request)
        for branch, limits in ranges.items():
            model.layer.get_submodule(branch)(-limits[:, None, :])
        processor.postprocess(request)
        for branch, limits in ranges.items():
            expected = limits[:, None, :].expand(-1, 3, -1)
            actual = model.layer.get_submodule(branch)(torch.full_like(expected, 100.0))
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_postprocess_replaces_observer_with_int8_ir_when_per_channel_calibrated(self):
        from msmodelslim.core.quantization_algorithm.quant.fa3.processor import _FA3PerChannelObserver

        details = {
            "fa_v": create_qconfig(QDType.INT8, QScope.PER_CHANNEL).model_dump(),
        }
        model = create_simple_model()
        config = create_processor_config(include=["layer.fa_v"], details=details)
        processor = FA3QuantProcessor(model, config, self.adapter)

        layer = nn.Module()
        observer = _FA3PerChannelObserver(name="layer.fa_v")
        layer.fa_v = observer
        model.layer = layer
        observer(torch.randn(2, 4, 10, 16))  # 通道 = H*D = 4*16 = 64

        request = BatchProcessRequest(name="layer", module=layer, datas=None, outputs=None)
        processor.postprocess(request)
        self.assertIsInstance(layer.fa_v, INT8FakeQuantActivationPerChannel)
        self.assertEqual(layer.fa_v.x_q_scheme.dtype, QDType.INT8)
        self.assertEqual(layer.fa_v.x_q_scheme.scope, QScope.PER_CHANNEL)
        self.assertEqual(tuple(layer.fa_v.input_scale.shape), (64,))
        out = layer.fa_v(torch.randn(1, 4, 3, 16))
        self.assertEqual(out.shape, (1, 4, 3, 16))

    def test_postprocess_raises_UnsupportedError_when_per_channel_no_calibration_data(self):
        from msmodelslim.core.quantization_algorithm.quant.fa3.processor import _FA3PerChannelObserver

        details = {
            "fa_v": create_qconfig(QDType.MXFP8, QScope.PER_CHANNEL).model_dump(),
        }
        model = create_simple_model()
        config = create_processor_config(include=["layer.fa_v"], details=details)
        processor = FA3QuantProcessor(model, config, self.adapter)

        layer = nn.Module()
        layer.fa_v = _FA3PerChannelObserver(name="layer.fa_v")
        model.layer = layer
        request = BatchProcessRequest(name="layer", module=layer, datas=None, outputs=None)
        with self.assertRaises(UnsupportedError):
            processor.postprocess(request)


class TestFA3PerChannelObserver(unittest.TestCase):
    """对应 processor._FA3PerChannelObserver"""

    def test_min_val_is_None_when_no_update(self):
        from msmodelslim.core.quantization_algorithm.quant.fa3.processor import _FA3PerChannelObserver

        observer = _FA3PerChannelObserver(name="fa_v")
        self.assertIsNone(observer.min_val)
        self.assertIsNone(observer.max_val)

    def test_forward_updates_channel_minmax_when_4d_input(self):
        from msmodelslim.core.quantization_algorithm.quant.fa3.processor import _FA3PerChannelObserver

        observer = _FA3PerChannelObserver(name="fa_v")
        # B=1, H=2, S=3, D=4 → 通道 = H*D = 8
        x = torch.zeros(1, 2, 3, 4)
        x[0, 0, 0, 0] = -2.0
        x[0, 0, 0, 1] = 3.0
        out = observer(x)
        self.assertIs(out, x)
        # head 并入通道: (h0,d0)=-2, (h0,d1)=3, 其余通道全 0
        self.assertEqual(tuple(observer.min_val.shape), (8,))
        self.assertEqual(tuple(observer.max_val.shape), (8,))
        self.assertTrue(torch.allclose(observer.min_val, torch.tensor([-2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])))
        self.assertTrue(torch.allclose(observer.max_val, torch.tensor([0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])))


@pytest.mark.parametrize("scope", [QScope.PER_TENSOR, QScope.PER_HEAD])
@pytest.mark.parametrize(
    ("method", "ext", "fixed_scale"),
    [
        ("static", {"static_scale": 8}, 8.0),
        ("static", {"static_scale": 15}, 15.0),
        ("static", {"static_scale": 32768}, 32768.0),
        ("static", {"static_scale": "15"}, 8.0),
        ("static", {"static_scale": 16}, 8.0),
        ("static", {}, 8.0),
        ("static", {"static_scale": None}, 8.0),
        ("minmax", {}, None),
    ],
)
def test_fa3_hif8_installs_ir_when_static_scope_is_selected(scope, method, ext, fixed_scale):
    model = nn.Module()
    request = BatchProcessRequest(name="", module=model, datas=[])
    adapter = create_mock_adapter()
    adapter.inject_fa3_placeholders.side_effect = lambda _, module, should_inject: module.add_module(
        "fa_q", FA3QuantPlaceHolder(num_heads=2)
    )
    config = create_processor_config(
        qconfig=QConfig(dtype=QDType.HiF8, scope=scope, symmetric=True, method=method, ext=ext),
    )
    processor = FA3QuantProcessor(model, config, adapter)

    assert processor.is_data_free() == (method == "static")
    processor.preprocess(request)
    if method == "static":
        assert isinstance(model.fa_q, FA3QuantPlaceHolder)
        with patch("msmodelslim.core.quantization_algorithm.quant.fa3.processor.calculate_qparam") as calculate:
            processor.process(request)
            processor.postprocess(request)
        calculate.assert_not_called()
    else:
        samples = torch.tensor([32768.0, 65536.0]).reshape(1, 2, 1, 1)
        torch.testing.assert_close(model.fa_q(samples), samples)
        processor.postprocess(request)

    if scope == QScope.PER_TENSOR:
        assert isinstance(model.fa_q, HIF8FakeQuantActivationPerTensor)
        expected = torch.tensor([2.0 if fixed_scale is None else fixed_scale])
    else:
        assert isinstance(model.fa_q, HIF8FakeQuantActivationPerHead)
        expected = torch.tensor([1.0, 2.0]) if fixed_scale is None else torch.full((2,), fixed_scale)
    torch.testing.assert_close(model.fa_q.input_scale, expected)


@pytest.mark.parametrize("shared,expected_scale", [(False, 1.0), (True, 2.0)])
def test_fa3_per_tensor_uses_global_extrema_when_module_is_shared(shared, expected_scale):
    model = nn.Module()
    model.layer = nn.Module()
    model.layer.fa_q = FA3QuantPlaceHolder()
    request = BatchProcessRequest(name="layer", module=model.layer, datas=[])
    config = create_processor_config(qconfig=create_qconfig(QDType.HiF8, QScope.PER_TENSOR))
    processor = FA3QuantProcessor(model, config, create_mock_adapter())
    helper = Mock()
    helper.is_shared.return_value = shared
    samples = torch.tensor([-16384.0, 32768.0]).reshape(1, 1, 1, 2)

    def sync_extreme(value, op):
        value.fill_(-65536.0 if op == "min" else 32768.0)

    with (
        patch("msmodelslim.core.quantization_algorithm.quant.fa3.processor.dist.is_initialized", return_value=True),
        patch("msmodelslim.core.quantization_algorithm.quant.fa3.processor.DistHelper", return_value=helper),
        patch("msmodelslim.core.observer.minmax.sync_base_operation", side_effect=sync_extreme) as sync,
    ):
        processor.preprocess(request)
        assert model.layer.fa_q(samples) is samples

    helper.is_shared.assert_called_once_with("layer.fa_q")
    assert [call.kwargs["op"] for call in sync.call_args_list] == (["min", "max"] if shared else [])

    processor.postprocess(request)
    torch.testing.assert_close(model.layer.fa_q.input_scale, torch.tensor([expected_scale]))


def test_fa3_postprocess_rejects_fixed_per_head_scale_when_adapter_omits_num_heads():
    model = nn.Module()
    request = BatchProcessRequest(name="", module=model, datas=[])
    adapter = create_mock_adapter()
    adapter.inject_fa3_placeholders.side_effect = lambda _, module, should_inject: module.add_module(
        "fa_q", FA3QuantPlaceHolder()
    )
    config = create_processor_config(qconfig=create_qconfig(QDType.HiF8, QScope.PER_HEAD, method="static"))
    processor = FA3QuantProcessor(model, config, adapter)

    processor.preprocess(request)
    with pytest.raises(SchemaValidateError, match="The model adapter did not declare num_heads for FA3 node 'fa_q'"):
        processor.postprocess(request)


@pytest.mark.parametrize("dtype, scope", [(QDType.INT8, QScope.PER_HEAD), (QDType.FP8_E4M3, QScope.PER_TENSOR)])
def test_fa3_postprocess_rejects_fixed_scale_when_dtype_is_not_hif8(dtype, scope):
    model = nn.Module()
    request = BatchProcessRequest(name="", module=model, datas=[])
    adapter = create_mock_adapter()
    adapter.inject_fa3_placeholders.side_effect = lambda _, module, should_inject: module.add_module(
        "fa_q", FA3QuantPlaceHolder(num_heads=2)
    )
    config = create_processor_config(
        qconfig=QConfig(dtype=dtype, scope=scope, symmetric=True, method="static"),
    )
    processor = FA3QuantProcessor(model, config, adapter)

    processor.preprocess(request)
    with pytest.raises(UnsupportedError, match="supports only HiF8"):
        processor.postprocess(request)


if __name__ == '__main__':
    unittest.main()
