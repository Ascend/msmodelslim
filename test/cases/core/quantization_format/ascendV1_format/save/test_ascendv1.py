#!/usr/bin/env python
# -*- coding: UTF-8 -*-
# pylint: disable=redefined-outer-name,too-many-lines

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

import json
import os
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from safetensors.torch import load_file
from torch import nn

import msmodelslim.core.quantization_schema as qir
from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.quantization_algorithm.quant.fa3 import (
    FA3QuantAdapterInterface,
    FA3QuantPlaceHolder,
    FA3QuantProcessor,
    FA3QuantProcessorConfig,
)
from msmodelslim.core.quantization_format.ascendV1_format.save.interface import AscendV1GlobalModelDtypeInterface
from msmodelslim.core.quantization_schema import AutoFakeQuantDynamicCache
from msmodelslim.core.convert.types import IRKind, SourceIR, TensorRef
from msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1 import (
    ASCENDV1_DESC_JSON_NAME,
    ASCENDV1_SAFETENSORS_NAME,
    WEIGHT_GROUP_SIZES_KEY,
    AscendV1Config,
    AscendV1Saver,
    copy_files,
)
from msmodelslim.model import IModel
from msmodelslim.core.quantizer.base import QConfig
from msmodelslim.utils.exception import SchemaValidateError
from msmodelslim.core.quantization_schema.qal import QParam, QScheme, QStorage, QScope, QDType


def _make_w8a8_static_module(out_features=4, in_features=8):
    """Build a minimal W8A8StaticFakeQuantLinear for testing."""
    input_scale = torch.tensor([0.5], dtype=torch.float32)
    input_offset = torch.tensor([0.0], dtype=torch.float32)
    weight_scale = torch.ones(out_features, dtype=torch.float32) * 0.1
    weight = torch.randint(-128, 127, (out_features, in_features), dtype=torch.int8)
    bias = torch.zeros(out_features, dtype=torch.float32)

    x_q_param = QParam(
        scheme=QScheme(scope=QScope.PER_TENSOR, dtype=QDType.INT8, symmetric=False),
        ext={"scale": input_scale, "offset": input_offset},
    )
    w_q_param = QParam(
        scheme=QScheme(scope=QScope.PER_CHANNEL, dtype=QDType.INT8, symmetric=True),
        ext={"scale": weight_scale},
    )
    w_q = QStorage(dtype=QDType.INT8, value=weight)
    return qir.W8A8StaticFakeQuantLinear(x_q_param, w_q_param, w_q, bias)


class AdapterBf16(AscendV1GlobalModelDtypeInterface):
    """Adapter that reports bfloat16."""

    def __init__(self, model_path):
        self._model_path = Path(model_path)

    @property
    def model_path(self):
        return self._model_path

    def get_global_model_torch_dtype(self):
        return torch.bfloat16


class AdapterFloat32(AscendV1GlobalModelDtypeInterface):
    """Adapter that reports float32."""

    def __init__(self, model_path):
        self._model_path = Path(model_path)

    @property
    def model_path(self):
        return self._model_path

    def get_global_model_torch_dtype(self):
        return torch.float32


class TestResolveIsBf16FromAdapter:
    """Tests for AscendV1Saver._resolve_is_bf16_from_adapter (and thus _global_torch_dtype_is_bf16)."""

    @pytest.fixture
    def temp_dir(self):
        d = tempfile.mkdtemp()
        yield d
        if os.path.exists(d):
            shutil.rmtree(d)

    @patch("msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1.dist.is_initialized")
    def test_adapter_bf16_returns_true(self, mock_dist_init, temp_dir):
        mock_dist_init.return_value = False
        config = AscendV1Config(save_directory=temp_dir)
        model = nn.Linear(2, 2)
        adapter = AdapterBf16(temp_dir)
        saver = AscendV1Saver(model, config, adapter)
        assert saver._global_torch_dtype_is_bf16 is True

    @patch("msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1.dist.is_initialized")
    def test_adapter_float32_returns_false(self, mock_dist_init, temp_dir):
        mock_dist_init.return_value = False
        config = AscendV1Config(save_directory=temp_dir)
        model = nn.Linear(2, 2)
        adapter = AdapterFloat32(temp_dir)
        saver = AscendV1Saver(model, config, adapter)
        assert saver._global_torch_dtype_is_bf16 is False

    @patch("msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1.dist.is_initialized")
    def test_adapter_non_interface_returns_false(self, mock_dist_init, temp_dir):
        mock_dist_init.return_value = False
        config = AscendV1Config(save_directory=temp_dir)
        model = nn.Linear(2, 2)
        adapter = MagicMock()
        adapter.model_path = Path(temp_dir)
        saver = AscendV1Saver(model, config, adapter)
        assert saver._global_torch_dtype_is_bf16 is False


class TestW8A8DeqScaleWriteDtype:
    """W8A8 on_w8a8_static writes deq_scale as float32 when bf16, int64 when not bf16."""

    @pytest.fixture
    def temp_dir(self):
        d = tempfile.mkdtemp()
        yield d
        if os.path.exists(d):
            shutil.rmtree(d)

    @patch("msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1.dist.is_initialized")
    def test_w8a8_static_deq_scale_int64_when_not_bf16(self, mock_dist_init, temp_dir):
        mock_dist_init.return_value = False
        config = AscendV1Config(save_directory=temp_dir)
        model = nn.Linear(2, 2)
        adapter = AdapterFloat32(temp_dir)
        saver = AscendV1Saver(model, config, adapter)
        w8a8_module = _make_w8a8_static_module()

        with patch.object(saver, "write_tensor") as mock_write:
            saver.on_w8a8_static("layer.linear", w8a8_module)

        deq_calls = [c for c in mock_write.call_args_list if c[0][0].endswith(".deq_scale")]
        assert len(deq_calls) == 1
        _, _, tensor = deq_calls[0][0]
        assert tensor.dtype == torch.int64

    @patch("msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1.dist.is_initialized")
    def test_w8a8_static_deq_scale_float32_when_bf16(self, mock_dist_init, temp_dir):
        mock_dist_init.return_value = False
        config = AscendV1Config(save_directory=temp_dir)
        model = nn.Linear(2, 2)
        adapter = AdapterBf16(temp_dir)
        saver = AscendV1Saver(model, config, adapter)
        w8a8_module = _make_w8a8_static_module()

        with patch.object(saver, "write_tensor") as mock_write:
            saver.on_w8a8_static("layer.linear", w8a8_module)

        deq_calls = [c for c in mock_write.call_args_list if c[0][0].endswith(".deq_scale")]
        assert len(deq_calls) == 1
        _, _, tensor = deq_calls[0][0]
        assert tensor.dtype == torch.float32


class TestAscendV1CopyFiles:
    """Tests for AscendV1 description copy protection."""

    def test_copy_files_skips_quant_description_when_source_has_one(self, tmp_path):
        input_path = tmp_path / "input"
        output_path = tmp_path / "output"
        input_path.mkdir()
        output_path.mkdir()
        (input_path / ASCENDV1_DESC_JSON_NAME).write_text("{}", encoding="utf-8")
        (input_path / "config.json").write_text("{}", encoding="utf-8")

        copy_files(str(input_path), str(output_path))

        assert (output_path / "config.json").exists()
        assert not (output_path / ASCENDV1_DESC_JSON_NAME).exists()


def _make_mock_saver():
    """
    创建一个 AscendV1Saver 实例，但跳过 __init__，
    并手动注入 mock 属性，方便测试各个方法。
    """
    with patch.object(AscendV1Saver, '__init__', return_value=None):
        saver = AscendV1Saver(model=None, config=None, adapter=None)
    saver.write_tensor = MagicMock()
    saver.json_append = {}
    saver.json_writer = MagicMock()
    saver.json_writer.write = MagicMock()
    saver.fa_quant_states = {}  # 用于 update_fa_quant_type 的状态记录
    saver.model_quant_type = "Unknown"
    return saver


def _make_int8_per_head_module(input_scale=None, dtype='int8', scope='STATIC'):
    module = MagicMock(spec=qir.INT8FakeQuantActivationPerHead)
    if input_scale is None:
        module.input_scale = torch.tensor([0.1], dtype=torch.float32)
    else:
        module.input_scale = torch.tensor(input_scale, dtype=torch.float32)
    module.x_q_scheme = MagicMock()
    module.x_q_scheme.dtype = dtype
    module.x_q_scheme.scope = QScope.PER_TOKEN if scope.upper() == 'DYNAMIC' else QScope.PER_TENSOR
    return module


def _make_int8_per_channel_module(input_scale=None):
    module = MagicMock(spec=qir.INT8FakeQuantActivationPerChannel)
    if input_scale is None:
        module.input_scale = torch.tensor([0.15, 0.25], dtype=torch.float32)
    else:
        module.input_scale = torch.tensor(input_scale, dtype=torch.float32)
    module.x_q_scheme = MagicMock()
    module.x_q_scheme.dtype = QDType.INT8
    module.x_q_scheme.scope = QScope.PER_CHANNEL
    return module


def _make_fp8_per_head_module(input_scale=None, dtype='fp8_e4m3', scope='STATIC'):
    module = MagicMock(spec=qir.FP8FakeQuantActivationPerHead)
    if input_scale is None:
        module.input_scale = torch.tensor([0.2], dtype=torch.float32)
    else:
        module.input_scale = torch.tensor(input_scale, dtype=torch.float32)
    module.x_q_scheme = MagicMock()
    module.x_q_scheme.dtype = dtype
    module.x_q_scheme.scope = QScope.PER_TOKEN if scope.upper() == 'DYNAMIC' else QScope.PER_TENSOR
    return module


def _make_per_token_module(dtype='fp8_e4m3', scope='DYNAMIC'):
    module = MagicMock(spec=qir.FakeQuantActivationPerToken)
    module.x_q_scheme = MagicMock()
    module.x_q_scheme.dtype = dtype
    module.x_q_scheme.scope = QScope.PER_TOKEN if scope.upper() == 'DYNAMIC' else QScope.PER_TENSOR
    return module


class TestOnInt8ActivationPerHead:
    """on_int8_activation_per_head 方法的行为"""

    def test_writes_scale_and_int8_offset_when_called(self):
        """正常调用时应写入 scale 和 int8 offset，并设置 fa_quant_type"""
        saver = _make_mock_saver()
        prefix = "model.layers.0.self_attn.fa_k"
        module = _make_int8_per_head_module(input_scale=[0.15])

        saver.on_int8_activation_per_head(prefix, module)

        # 检查 write_tensor 被调用两次
        assert saver.write_tensor.call_count == 2
        # 第一次：scale
        args1 = saver.write_tensor.call_args_list[0][0]
        assert args1[0] == prefix + ".scale"
        assert args1[1] == "FAQuant"
        # scale 应该被 unsqueeze(-1) 过，从 1D 变成 2D (1,1)
        expected_scale = torch.tensor([0.15], dtype=torch.float32).unsqueeze(-1)
        assert torch.equal(args1[2], expected_scale)

        # 第二次：offset，dtype 为 int8
        args2 = saver.write_tensor.call_args_list[1][0]
        assert args2[0] == prefix + ".offset"
        assert args2[1] == "FAQuant"
        assert args2[2].dtype == torch.int8
        assert args2[2].shape == expected_scale.shape
        assert (args2[2] == 0).all()

        # json_append 中应设置 'fa_quant_type': 'FAKQuant'
        assert saver.json_append.get('fa_quant_type') == "FAKQuant"


class TestOnInt8ActivationPerChannel:
    """on_int8_activation_per_channel: FA V 路 INT8 per-channel 静态导出。"""

    def test_writes_float32_scale_and_zero_int8_offset(self):
        saver = _make_mock_saver()
        prefix = "model.layers.0.self_attn.fa_v"
        module = _make_int8_per_channel_module(input_scale=[0.15, 0.25])

        saver.on_int8_activation_per_channel(prefix, module)

        assert saver.write_tensor.call_count == 2
        scale_args = saver.write_tensor.call_args_list[0][0]
        assert scale_args[0] == prefix + ".scale"
        assert scale_args[1] == "FAQuant"
        assert scale_args[2].dtype == torch.float32
        assert scale_args[2].shape == (2, 1)
        assert torch.equal(scale_args[2].reshape(-1), torch.tensor([0.15, 0.25]))

        offset_args = saver.write_tensor.call_args_list[1][0]
        assert offset_args[0] == prefix + ".offset"
        assert offset_args[1] == "FAQuant"
        assert offset_args[2].dtype == torch.int8
        assert offset_args[2].shape == (2, 1)
        assert (offset_args[2] == 0).all()

        saver.json_writer.write.assert_called_with("model.layers.0.self_attn.quant_type", "V_INT8_PER_CHANNEL")
        assert saver.json_append.get("fa_quant_type") == "FAKQuant"


class TestOnFp8ActivationPerHead:
    """on_fp8_activation_per_head 方法的行为"""

    def test_writes_scale_and_float32_offset_when_called(self):
        saver = _make_mock_saver()
        prefix = "model.layers.1.self_attn.fa_v"
        module = _make_fp8_per_head_module(input_scale=[0.3, 0.4])

        saver.on_fp8_activation_per_head(prefix, module)

        assert saver.write_tensor.call_count == 2
        # scale
        args_scale = saver.write_tensor.call_args_list[0][0]
        assert args_scale[0] == prefix + ".scale"
        assert args_scale[1] == "FAQuant"
        # offset
        args_off = saver.write_tensor.call_args_list[1][0]
        assert args_off[0] == prefix + ".offset"
        assert args_off[1] == "FAQuant"
        # offset 应为 float32，而非 int8
        assert args_off[2].dtype == torch.float32
        assert args_off[2].shape == args_scale[2].shape
        # fa_quant_type 同样设置为 FAKQuant
        assert saver.json_append.get('fa_quant_type') == "FAKQuant"


class TestOnHif8ActivationStatic:
    """HiF8 FA3 静态量化导出：per-head 与 per-tensor 均仅写 .scale、不写 .offset"""

    def test_per_head_writes_only_scale_without_offset_when_called(self):
        saver = _make_mock_saver()
        prefix = "model.layers.0.self_attn.fa_k"
        module = MagicMock(spec=qir.HIF8FakeQuantActivationPerHead)
        module.input_scale = torch.tensor([8.0, 15.0], dtype=torch.float32)
        module.x_q_scheme = MagicMock()
        module.x_q_scheme.dtype = QDType.HiF8
        module.x_q_scheme.scope = QScope.PER_HEAD

        saver.on_hif8_activation_per_head(prefix, module)

        assert saver.write_tensor.call_count == 1
        args_scale = saver.write_tensor.call_args_list[0][0]
        assert args_scale[0] == prefix + ".scale"
        assert args_scale[1] == "FAQuant"
        expected_scale = torch.tensor([8.0, 15.0], dtype=torch.float32).unsqueeze(-1)
        assert args_scale[2].dtype == torch.float32
        assert torch.equal(args_scale[2], expected_scale)
        assert not any(c[0][0].endswith(".offset") for c in saver.write_tensor.call_args_list)
        saver.json_writer.write.assert_called_once_with("model.layers.0.self_attn.quant_type", "K_HIF8")
        assert saver.json_append.get("fa_quant_type") == "FAKQuant"

    def test_per_tensor_writes_only_scale_without_offset_when_called(self):
        saver = _make_mock_saver()
        prefix = "model.layers.0.self_attn.fa_q"
        module = MagicMock(spec=qir.HIF8FakeQuantActivationPerTensor)
        module.input_scale = torch.tensor(8.0, dtype=torch.float32)
        module.x_q_scheme = MagicMock()
        module.x_q_scheme.dtype = QDType.HiF8
        module.x_q_scheme.scope = QScope.PER_TENSOR

        saver.on_hif8_activation_per_tensor(prefix, module)

        assert saver.write_tensor.call_count == 1
        args_scale = saver.write_tensor.call_args_list[0][0]
        assert args_scale[0] == prefix + ".scale"
        assert args_scale[1] == "FAQuant"
        assert args_scale[2].dtype == torch.float32
        assert torch.equal(args_scale[2], torch.tensor([8.0], dtype=torch.float32))
        assert not any(c[0][0].endswith(".offset") for c in saver.write_tensor.call_args_list)
        saver.json_writer.write.assert_called_once_with("model.layers.0.self_attn.quant_type", "Q_HIF8_PER_TENSOR")
        assert saver.json_append.get("fa_quant_type") == "FAKQuant"


@pytest.mark.parametrize("branch", ["q", "k", "v"])
def test_on_hif4_activation_per_channel_sets_faquant_when_saving_one_branch(branch):
    """场景：单独保存一个 HiF4 静态分支。预期：直接写入全局标记和该分支的尺度。"""
    saver = _make_mock_saver()
    prefix = f"attn.fa_{branch}"
    module = MagicMock(spec=qir.HIF4FakeQuantActivationPerChannel)
    module.x_q_scheme = qir.hif4_per_channel_sym
    module.scale_factor = module.scale_lv2 = module.scale_lv3 = torch.ones(2)

    saver.on_hif4_activation_per_channel(prefix, module)

    assert saver.json_append["fa_quant_type"] == "FAQuant"
    saver.json_writer.write.assert_called_once_with("attn.quant_type", f"{branch.upper()}_HIF4_PER_CHANNEL")
    assert saver.write_tensor.call_count == 1
    assert saver.write_tensor.call_args.args[:2] == (prefix + ".scale", "FAQuant")


class TestOnMxfp8ActivationPerChannel:
    """on_mxfp8_activation_per_channel：FA V 路 MXFP8 per-channel 静态导出"""

    def test_write_tensor_writes_uint8_e8m0_scale_when_called(self):
        saver = _make_mock_saver()
        prefix = "model.layers.0.self_attn.fa_v"
        module = MagicMock(spec=qir.MXFP8FakeQuantActivationPerChannel)
        # shared_exp = [-1, 0] → uint8 [126, 127]
        module.input_scale = torch.tensor([-1.0, 0.0], dtype=torch.float32)
        module.x_q_scheme = MagicMock()
        module.x_q_scheme.dtype = QDType.MXFP8
        module.x_q_scheme.scope = QScope.PER_CHANNEL

        saver.on_mxfp8_activation_per_channel(prefix, module)

        assert saver.write_tensor.call_count == 2
        scale_args = saver.write_tensor.call_args_list[0][0]
        assert scale_args[0] == prefix + ".scale"
        assert scale_args[1] == "FAQuant"
        assert scale_args[2].dtype == torch.uint8
        assert torch.equal(scale_args[2].reshape(-1), torch.tensor([126, 127], dtype=torch.uint8))
        offset_args = saver.write_tensor.call_args_list[1][0]
        assert offset_args[0] == prefix + ".offset"
        assert offset_args[1] == "FAQuant"
        assert offset_args[2].dtype == torch.uint8
        assert (offset_args[2] == 0).all()
        assert saver.json_append.get("fa_quant_type") == "FAKQuant"


class TestOnActivationPerToken:
    """on_activation_per_token 方法应仅触发 update_fa_quant_type"""

    def test_only_calls_update_fa_quant_type_when_called(self):
        saver = _make_mock_saver()
        prefix = "model.layers.2.self_attn.fa_q"
        module = _make_per_token_module(dtype='fp8_e4m3', scope='DYNAMIC')

        with patch.object(saver, 'update_fa_quant_type') as mock_update:
            saver.on_activation_per_token(prefix, module)

        mock_update.assert_called_once_with(prefix, module)
        # 不应调用 write_tensor 或修改 json_append
        saver.write_tensor.assert_not_called()
        assert 'fa_quant_type' not in saver.json_append


class TestUpdateFaQuantType:
    """update_fa_quant_type 的 quant_type 字符串生成规则"""

    def _call_update(self, saver, prefix, module):
        """快捷调用，直接执行被测方法"""
        saver.update_fa_quant_type(prefix, module)

    def _assert_json_write(self, saver, expected_key, expected_value):
        """验证 json_writer.write 被调用并传入正确的键值"""
        saver.json_writer.write.assert_called_once_with(expected_key, expected_value)
        saver.json_writer.write.reset_mock()

    def test_single_q_static_fp8_generates_fp8(self):
        """单个 Q 激活，FP8 静态 -> 'FP8'"""
        saver = _make_mock_saver()
        prefix = "layers.0.self_attn.fa_q"
        module = _make_fp8_per_head_module(dtype='fp8_e4m3', scope='STATIC')

        self._call_update(saver, prefix, module)
        self._assert_json_write(saver, "layers.0.self_attn.quant_type", "Q_FP8")

    def test_single_q_dynamic_int8_generates_int8_dynamic(self):
        """单个 Q 激活，INT8 动态 -> 'INT8_DYNAMIC'"""
        saver = _make_mock_saver()
        prefix = "layers.0.self_attn.fa_q"
        module = _make_int8_per_head_module(dtype='int8', scope='DYNAMIC')

        self._call_update(saver, prefix, module)
        self._assert_json_write(saver, "layers.0.self_attn.quant_type", "Q_INT8_DYNAMIC")

    def test_qkv_all_static_fp8_generates_fp8(self):
        """Q、K、V 都是 FP8 STATIC，合并为 QKV 前缀省略 -> 'FP8'"""
        saver = _make_mock_saver()
        # 依次添加 Q, K, V
        for act in ['Q', 'K', 'V']:
            prefix = f"layers.1.self_attn.fa_{act.lower()}"
            module = _make_fp8_per_head_module(dtype='fp8_e4m3', scope='STATIC')
            self._call_update(saver, prefix, module)
            # 中间调用会多次写 json，最后一个调用决定最终值
        # 最后一次写入应该覆盖为合并结果
        saver.json_writer.write.assert_called_with("layers.1.self_attn.quant_type", "FP8")

    def test_qkv_all_dynamic_fp8_generates_fp8_dynamic(self):
        """Q、K、V 都是 FP8 DYNAMIC，合并后为 'FP8_DYNAMIC'"""
        saver = _make_mock_saver()
        for act in ['Q', 'K', 'V']:
            prefix = f"layers.2.self_attn.fa_{act.lower()}"
            module = _make_fp8_per_head_module(dtype='fp8_e4m3', scope='DYNAMIC')
            self._call_update(saver, prefix, module)
        saver.json_writer.write.assert_called_with("layers.2.self_attn.quant_type", "FP8_DYNAMIC")

    def test_q_int8_k_fp8_v_int8_generates_mixed_parts(self):
        """
        Q: INT8 STATIC, K: FP8 STATIC, V: INT8 STATIC
        组1 (INT8): Q,V -> 'QV_INT8'
        组2 (FP8): K   -> 'K_FP8'
        最终: 'QV_INT8_K_FP8'
        """
        saver = _make_mock_saver()
        # Q: int8 static
        self._call_update(saver, "l.s.fa_q", _make_int8_per_head_module(dtype='int8', scope='STATIC'))
        # K: fp8 static
        self._call_update(saver, "l.s.fa_k", _make_fp8_per_head_module(dtype='fp8_e4m3', scope='STATIC'))
        # V: int8 static
        self._call_update(saver, "l.s.fa_v", _make_int8_per_head_module(dtype='int8', scope='STATIC'))

        saver.json_writer.write.assert_called_with("l.s.quant_type", "QV_INT8_K_FP8")

    def test_qkvp_mixed_with_dynamic_and_static_omits_proper_prefixes(self):
        """
        Q: FP8 DYNAMIC, K: FP8 STATIC, V: FP8 STATIC, P: FP8 DYNAMIC
        组1 (FP8 DYNAMIC): Q,P -> 'QP_FP8_DYNAMIC'
        组2 (FP8 STATIC):  K,V -> 'KV_FP8'
        最终: 'QP_FP8_DYNAMIC_KV_FP8'
        """
        saver = _make_mock_saver()
        self._call_update(saver, "l.s.fa_q", _make_fp8_per_head_module(dtype='fp8_e4m3', scope='DYNAMIC'))
        self._call_update(saver, "l.s.fa_k", _make_fp8_per_head_module(dtype='fp8_e4m3', scope='STATIC'))
        self._call_update(saver, "l.s.fa_v", _make_fp8_per_head_module(dtype='fp8_e4m3', scope='STATIC'))
        self._call_update(saver, "l.s.fa_p", _make_fp8_per_head_module(dtype='fp8_e4m3', scope='DYNAMIC'))

        saver.json_writer.write.assert_called_with("l.s.quant_type", "QP_FP8_DYNAMIC_KV_FP8")

    def test_unsupported_dtype_raises_schema_error(self):
        """当 dtype 不在 DTYPE_PREFIX_MAP 中时，应抛出 SchemaValidateError"""
        saver = _make_mock_saver()
        # 使用一个不存在的 dtype
        module = _make_int8_per_head_module(dtype='unknown_dtype', scope='STATIC')
        with pytest.raises(SchemaValidateError, match="Unsupported dtype"):
            self._call_update(saver, "l.s.fa_q", module)

    def test_same_config_merges_activations_in_correct_order(self):
        """
        确保合并时按 Q, K, V, P固定顺序收集激活。
        例如添加顺序为 V, Q, K 均为 INT8 DYNAMIC，最终应为 'INT8_DYNAMIC'（前缀省略，因为 QKV 齐全）。
        """
        saver = _make_mock_saver()
        # 故意乱序添加
        self._call_update(saver, "l.s.fa_v", _make_int8_per_head_module(dtype='int8', scope='DYNAMIC'))
        self._call_update(saver, "l.s.fa_q", _make_int8_per_head_module(dtype='int8', scope='DYNAMIC'))
        self._call_update(saver, "l.s.fa_k", _make_int8_per_head_module(dtype='int8', scope='DYNAMIC'))

        saver.json_writer.write.assert_called_with("l.s.quant_type", "INT8_DYNAMIC")

    def test_partial_activations_keep_correct_prefix(self):
        """
        只有 K 和 V 都是 FP8 STATIC，应为 'KV_FP8'。
        """
        saver = _make_mock_saver()
        self._call_update(saver, "l.s.fa_k", _make_fp8_per_head_module(dtype='fp8_e4m3', scope='STATIC'))
        self._call_update(saver, "l.s.fa_v", _make_fp8_per_head_module(dtype='fp8_e4m3', scope='STATIC'))

        saver.json_writer.write.assert_called_with("l.s.quant_type", "KV_FP8")

    def test_update_fa_quant_type_writes_QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL_when_mixed(self):
        """Q/K MXFP8 per_block 动态 + V MXFP8 per_channel 静态"""
        saver = _make_mock_saver()
        qk = MagicMock()
        qk.x_q_scheme = MagicMock()
        qk.x_q_scheme.dtype = QDType.MXFP8
        qk.x_q_scheme.scope = QScope.PER_BLOCK
        v = MagicMock()
        v.x_q_scheme = MagicMock()
        v.x_q_scheme.dtype = QDType.MXFP8
        v.x_q_scheme.scope = QScope.PER_CHANNEL

        self._call_update(saver, "l.s.fa_q", qk)
        self._call_update(saver, "l.s.fa_k", qk)
        self._call_update(saver, "l.s.fa_v", v)

        saver.json_writer.write.assert_called_with("l.s.quant_type", "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL")


class TestUpdateGlobalFaQuantType:
    """测试 AscendV1Saver.update_global_fa_quant_type 方法"""

    def test_sets_value_when_value_not_none(self):
        """fa_quant_states 不为 None 时，应设置 states 值"""
        saver = _make_mock_saver()
        saver.fa_quant_states["model.layer.0.self_attn.fa_q"] = {"Q", "FP8"}
        AscendV1Saver.update_global_fa_quant_type(saver, states="FAQuant")
        assert saver.json_append["fa_quant_type"] == "FAQuant"

    def test_sets_to_none_when_states_is_none_and_fa_quant_states_not_none(self):
        """fa_quant_states 不为 None 但 states 为 None 时，fa_quant_type 应设为 None"""
        saver = _make_mock_saver()
        saver.fa_quant_states["model.layer.0.self_attn.fa_q"] = {"Q", "FP8"}
        AscendV1Saver.update_global_fa_quant_type(saver)
        assert saver.json_append["fa_quant_type"] is None

    def test_does_nothing_when_fa_quant_states_is_none(self):
        """fa_quant_states 为 None 时，json_append 不应有任何改动"""
        saver = _make_mock_saver()
        original_json = saver.json_append.copy()
        AscendV1Saver.update_global_fa_quant_type(saver, states="any_value")
        assert "fa_quant_type" not in saver.json_append
        assert saver.json_append == original_json

    def test_overwrites_with_none_when_states_is_none_and_fa_quant_states_not_none(self):
        """已有 fa_quant_type 且 states 为 None 时，值应变为 None"""
        saver = _make_mock_saver()
        saver.fa_quant_states["model.layer.0.self_attn.fa_q"] = {"Q", "FP8"}
        AscendV1Saver.update_global_fa_quant_type(saver, states="any_value")
        AscendV1Saver.update_global_fa_quant_type(saver)
        assert saver.json_append["fa_quant_type"] is None


class TestRecordFaLayerStates:
    """测试 AscendV1Saver.record_fa_layer_states"""

    def test_writes_per_parent_state_when_fa_quant_states_present(self):
        saver = _make_mock_saver()
        saver.fa_quant_states = {
            "model.layers.3.self_attn": {
                "Q": ["MXFP8", "DYNAMIC", ""],
                "V": ["MXFP8", "STATIC", "PER_CHANNEL"],
            },
        }
        saver.record_fa_layer_states()
        saver.json_writer.write.assert_called_once_with(
            "fa_layer_states/model.layers.3.self_attn",
            {"Q": ["MXFP8", "DYNAMIC", ""], "V": ["MXFP8", "STATIC", "PER_CHANNEL"]},
        )

    def test_skips_when_fa_quant_states_empty(self):
        saver = _make_mock_saver()
        saver.record_fa_layer_states()
        saver.json_writer.write.assert_not_called()


class TestAssembleFaQuantType:
    """测试 AscendV1Saver.assemble_fa_quant_type"""

    def test_assembles_QK_dynamic_V_per_channel_when_mixed(self):
        states = {
            "Q": ["MXFP8", "DYNAMIC", ""],
            "K": ["MXFP8", "DYNAMIC", ""],
            "V": ["MXFP8", "STATIC", "PER_CHANNEL"],
        }
        assert AscendV1Saver.assemble_fa_quant_type(states) == "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL"

    def test_assembles_single_scope_omits_prefix_when_QKV_identical(self):
        states = {"Q": ["INT8", "STATIC", ""], "K": ["INT8", "STATIC", ""], "V": ["INT8", "STATIC", ""]}
        assert AscendV1Saver.assemble_fa_quant_type(states) == "INT8"

    def test_assembles_V_int8_per_channel_when_V_uses_int8(self):
        states = {
            "Q": ["MXFP8", "DYNAMIC", ""],
            "K": ["MXFP8", "DYNAMIC", ""],
            "V": ["INT8", "STATIC", "PER_CHANNEL"],
        }
        assert AscendV1Saver.assemble_fa_quant_type(states) == "QK_MXFP8_DYNAMIC_V_INT8_PER_CHANNEL"

    def test_assembles_partial_scope_keeps_act_prefix(self):
        states = {"V": ["MXFP8", "STATIC", "PER_CHANNEL"]}
        assert AscendV1Saver.assemble_fa_quant_type(states) == "V_MXFP8_PER_CHANNEL"


class TestMergeFaLayerStates:
    """测试 AscendV1Saver.merge_fa_layer_states"""

    def test_overwrites_layer_quant_type_with_merged_state_when_cross_rank(self):
        merged_meta = {"model.layers.3.self_attn.quant_type": "Q_MXFP8_DYNAMIC"}  # rank0 的部分串
        per_rank_layer_states = {
            "model.layers.3.self_attn": {
                "Q": ["MXFP8", "DYNAMIC", ""],
                "K": ["MXFP8", "DYNAMIC", ""],
                "V": ["MXFP8", "STATIC", "PER_CHANNEL"],
            }
        }
        AscendV1Saver.merge_fa_layer_states(merged_meta, per_rank_layer_states)
        assert merged_meta["model.layers.3.self_attn.quant_type"] == "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL"

    def test_leaves_other_quant_type_untouched_when_no_fa_state(self):
        merged_meta = {"some.linear.quant_type": "W8A8"}
        AscendV1Saver.merge_fa_layer_states(merged_meta, {})
        assert merged_meta["some.linear.quant_type"] == "W8A8"


class _MinimalIModel(IModel):
    """最小 IModel 实现，供 post_run 契约测试使用。"""

    def __init__(self, model_path):
        self._path = Path(model_path)

    @property
    def model_type(self):
        return "test"

    @property
    def model_path(self):
        return self._path

    @property
    def trust_remote_code(self):
        return False


def test_export_mxfp4_dynamic_qk_with_calibrated_per_channel_v(tmp_path):
    model = nn.Module()
    model.attn = nn.Module()
    for branch in ("fa_q", "fa_k", "fa_v"):
        model.attn.add_module(branch, FA3QuantPlaceHolder())
    dynamic = QConfig(dtype="mxfp4", scope="per_block", method="minmax", symmetric=True)
    static = QConfig(dtype="mxfp4", scope="per_channel", method="minmax", symmetric=True)
    config = FA3QuantProcessorConfig(details={"fa_q": dynamic, "fa_k": dynamic, "fa_v": static})
    processor = FA3QuantProcessor(model, config, MagicMock(spec=FA3QuantAdapterInterface))
    request = BatchProcessRequest(name="attn", module=model.attn)
    processor.preprocess(request)
    model.attn.fa_v(torch.tensor([[[[-1.0, 0.5], [0.0, 0.25]], [[4.0, 0.0], [1.0, -2.0]]]]))
    processor.postprocess(request)
    assert isinstance(model.attn.fa_v, qir.MXFP4FakeQuantActivationPerChannel)

    source, output = tmp_path / "source", tmp_path / "export"
    source.mkdir()
    output.mkdir()
    saver = AscendV1Saver(model, AscendV1Config(save_directory=str(output), part_file_size=0), _MinimalIModel(source))
    saver.postprocess(BatchProcessRequest(name="", module=model))
    saver.post_run()
    desc = json.loads((output / ASCENDV1_DESC_JSON_NAME).read_text(encoding="utf-8"))
    tensors = load_file(str(output / ASCENDV1_SAFETENSORS_NAME))
    assert desc["attn.quant_type"] == "QK_MXFP4_DYNAMIC_V_MXFP4_PER_CHANNEL"
    assert desc["fa_quant_type"] == "FAKQuant"
    assert desc["attn.fa_v.scale"] == desc["attn.fa_v.offset"] == "FAQuant"
    # 按 (head, dim) 展平，E8M0 指数 [-2, -3, 0, -1] 加偏置 127。
    expected = torch.tensor([[125], [124], [127], [126]], dtype=torch.uint8)
    torch.testing.assert_close(tensors["attn.fa_v.scale"], expected)
    torch.testing.assert_close(tensors["attn.fa_v.offset"], torch.zeros_like(expected))


@pytest.mark.parametrize("run_forward", [False, True], ids=["direct-export", "after-forward"])
@pytest.mark.parametrize(
    ("q_dtype", "expected_type"),
    [
        ("fp8_e4m3", "Q_FP8_PER_TENSOR_K_HIF4_DYNAMIC_V_HIF4_PER_CHANNEL"),
        ("hif4", "QK_HIF4_DYNAMIC_V_HIF4_PER_CHANNEL"),
    ],
)
def test_post_run_exports_independent_hif4_v_when_other_branches_follow_it(
    tmp_path, run_forward, q_dtype, expected_type
):
    """场景：多批次校准独立 V，Q/K 后保存。预期：V 的打包尺度和全局标记与 Q/K 无关。"""
    model = nn.Module()
    model.attn = nn.Module()
    for branch in ("fa_v", "fa_q", "fa_k"):
        model.attn.add_module(branch, FA3QuantPlaceHolder())
    config = FA3QuantProcessorConfig(
        details={
            "fa_v": QConfig(dtype="hif4", scope="per_channel", method="minmax", symmetric=True),
            "fa_q": QConfig(
                dtype=q_dtype, scope="per_block" if q_dtype == "hif4" else "per_tensor", method="minmax", symmetric=True
            ),
            "fa_k": QConfig(dtype="hif4", scope="per_block", method="minmax", symmetric=True),
        }
    )
    processor = FA3QuantProcessor(model, config, MagicMock(spec=FA3QuantAdapterInterface))
    request = BatchProcessRequest(name="attn", module=model.attn)
    processor.preprocess(request)
    first = torch.zeros(2, 2, 3, 3)
    first[1, 0, 2, 0], first[0, 1, 1, 1] = -7.0, 60.0
    model.attn.fa_q(torch.full((1, 4, 3, 3), 100.0))
    model.attn.fa_k(first - 200.0)
    model.attn.fa_v(first)
    model.attn.fa_v(torch.tensor([[[[0.0, 14.0, 0.0]], [[-28.0, 0.0, 3 * 2.0**-48]]]]))
    processor.postprocess(request)
    if run_forward:
        model.attn.fa_v(torch.full((1, 2, 5, 3), 100.0))

    source, output = tmp_path / "source", tmp_path / "export"
    source.mkdir()
    output.mkdir()
    saver = AscendV1Saver(model, AscendV1Config(save_directory=str(output), part_file_size=0), _MinimalIModel(source))
    saver.postprocess(BatchProcessRequest(name="", module=model))
    saver.post_run()
    desc = json.loads((output / ASCENDV1_DESC_JSON_NAME).read_text(encoding="utf-8"))
    tensors = load_file(str(output / ASCENDV1_SAFETENSORS_NAME))
    assert desc["attn.quant_type"] == expected_type
    assert desc["fa_quant_type"] == desc["attn.fa_v.scale"] == "FAQuant"
    assert "attn.fa_v.offset" not in tensors and "attn.fa_v.offset" not in desc
    assert "attn.fa_k.scale" not in tensors
    scale = tensors["attn.fa_v.scale"]
    assert scale.dtype == torch.float32
    # Each row holds E6M2 and the repeated Lv2/Lv3 shift bits for one (head, feature).
    words = torch.tensor([[-64], [-60], [0], [-56], [-52], [-65536]], dtype=torch.int32)
    torch.testing.assert_close(scale.view(torch.int32), words, rtol=0, atol=0)


class TestPostRunNotRecordFaLayerStatesOnSingleDevice:
    """单卡(非分布式)AscendV1Saver.post_run 不应落 fa_layer_states 内部 key。

    fa_layer_states/* 由 DistributedAscendV1Saver 在 merge 前写入、merge 后消费清理；
    普通 AscendV1Saver 没有 merge 阶段，若落盘会残留内部 key 污染导出件。
    """

    @patch("msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1.dist.is_initialized")
    def test_post_run_skips_record_when_single_device(self, mock_dist_init, tmp_path):
        mock_dist_init.return_value = False
        saver = AscendV1Saver(nn.Module(), AscendV1Config(save_directory=str(tmp_path)), _MinimalIModel(str(tmp_path)))
        saver.json_writer = MagicMock()
        saver.safetensors_writer = MagicMock()
        with (
            patch.object(saver, "record_fa_layer_states") as mock_record,
            patch("msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1.copy_files"),
            patch("msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1.remove_quantization_config"),
        ):
            saver.post_run()
        mock_record.assert_not_called()

    @patch("msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1.dist.is_initialized")
    def test_post_run_writes_no_internal_key_when_fa_states_present(self, mock_dist_init, tmp_path):
        mock_dist_init.return_value = False
        saver = AscendV1Saver(nn.Module(), AscendV1Config(save_directory=str(tmp_path)), _MinimalIModel(str(tmp_path)))
        saver.json_writer = MagicMock()
        saver.safetensors_writer = MagicMock()
        # 即使本 saver 见过 FA 分支(单卡完整拼串写入 quant_type), 也不应写内部聚合 key
        saver.fa_quant_states["model.layers.3.self_attn"] = {"V": ("MXFP8", "STATIC", "PER_CHANNEL")}
        with (
            patch("msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1.copy_files"),
            patch("msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1.remove_quantization_config"),
        ):
            saver.post_run()
        internal_keys = [
            c[0][0]
            for c in saver.json_writer.write.call_args_list
            if c[0][0].startswith(AscendV1Saver.FA_LAYER_STATE_PREFIX)
        ]
        assert internal_keys == []


class TestSingleVsMergedFaQuantTypeConsistent:
    """单卡拼串路径(update_fa_quant_type)与多卡 merge 聚合路径(assemble/merge)结果一致。

    同一层 Q/K/V 若全部由单卡处理, 最终 quant_type 应与跨 rank 拆分后
    merge 汇总拼出的完整串完全相同, 保证"单卡正确 = 多卡正确"。
    """

    def _make_module(self, dtype, scope):
        module = MagicMock()
        module.x_q_scheme = MagicMock()
        module.x_q_scheme.dtype = dtype
        module.x_q_scheme.scope = scope
        return module

    def test_single_device_string_equals_merged_string_when_branches_split_across_ranks(self):
        parent = "model.layers.3.self_attn"
        # 目标策略: QK MXFP8 per_block 动态 + V MXFP8 per_channel 静态
        qk_cfg = ("MXFP8", "DYNAMIC", "")
        v_cfg = ("MXFP8", "STATIC", "PER_CHANNEL")
        expected = "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL"

        # 单卡: 同一 saver 依序处理 Q/K/V
        single = _make_mock_saver()
        single.update_fa_quant_type(f"{parent}.fa_q", self._make_module(QDType.MXFP8, QScope.PER_BLOCK))
        single.update_fa_quant_type(f"{parent}.fa_k", self._make_module(QDType.MXFP8, QScope.PER_BLOCK))
        single.update_fa_quant_type(f"{parent}.fa_v", self._make_module(QDType.MXFP8, QScope.PER_CHANNEL))
        single_value = [c[0][1] for c in single.json_writer.write.call_args_list if c[0][0] == f"{parent}.quant_type"][
            -1
        ]
        assert single_value == expected

        # 多卡: 三个分支分布三个 rank, 每 rank 只写自己部分
        merged_meta = {}
        per_rank_layer_states = {}
        per_rank_layer_states.setdefault(parent, {})["Q"] = list(qk_cfg)
        per_rank_layer_states.setdefault(parent, {})["K"] = list(qk_cfg)
        per_rank_layer_states.setdefault(parent, {})["V"] = list(v_cfg)
        AscendV1Saver.merge_fa_layer_states(merged_meta, per_rank_layer_states)
        assert merged_meta[f"{parent}.quant_type"] == expected

    def test_single_and_merged_paths_both_emit_v_int8_per_channel(self):
        parent = "model.layers.4.self_attn"
        qk_cfg = ("MXFP8", "DYNAMIC", "")
        v_cfg = ("INT8", "STATIC", "PER_CHANNEL")
        expected = "QK_MXFP8_DYNAMIC_V_INT8_PER_CHANNEL"

        single = _make_mock_saver()
        single.update_fa_quant_type(f"{parent}.fa_q", self._make_module(QDType.MXFP8, QScope.PER_BLOCK))
        single.update_fa_quant_type(f"{parent}.fa_k", self._make_module(QDType.MXFP8, QScope.PER_BLOCK))
        single.update_fa_quant_type(f"{parent}.fa_v", self._make_module(QDType.INT8, QScope.PER_CHANNEL))
        single_value = [c[0][1] for c in single.json_writer.write.call_args_list if c[0][0] == f"{parent}.quant_type"][
            -1
        ]
        assert single_value == expected

        merged_meta = {}
        per_rank_layer_states = {parent: {"Q": list(qk_cfg), "K": list(qk_cfg), "V": list(v_cfg)}}
        AscendV1Saver.merge_fa_layer_states(merged_meta, per_rank_layer_states)
        assert merged_meta[f"{parent}.quant_type"] == expected


def test_copy_files_should_skip_source_quant_description(tmp_path):
    """AscendV1 FLOAT 作为输入时，源目录的 quant_model_description.json 不能被拷进产物。"""
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    (src / "config.json").write_text("{}", encoding="utf-8")
    (src / "quant_model_description.json").write_text('{"a.weight": "FLOAT"}', encoding="utf-8")
    (src / "model.safetensors.index.json").write_text('{"weight_map": {}}', encoding="utf-8")

    copy_files(str(src), str(dst))

    assert (dst / "config.json").exists()
    assert not (dst / "quant_model_description.json").exists()
    assert not (dst / "model.safetensors.index.json").exists()

    def test_fp4_dynamic_label_distinguishes_per_block_from_existing_per_token(self):
        saver = _make_mock_saver()
        saver.on_activation_per_block("attn.fa_q", self._make_module(QDType.FP4_E2M1, QScope.PER_BLOCK))
        saver.on_activation_per_token("attn.fa_k", self._make_module(QDType.FP4_E2M1, QScope.PER_TOKEN))
        saver.json_writer.write.assert_called_with(
            "attn.quant_type", "Q_FP4_E2M1_PER_BLOCK_DYNAMIC_K_FP4_E2M1_PER_TOKEN_DYNAMIC"
        )

    def test_merge_preserves_distinct_dynamic_scopes_with_static_fp8(self):
        parent = "model.layers.3.self_attn"
        rank_states = {
            "Q": ["FP8", "STATIC", "PER_TENSOR"],
            "K": ["FP4_E2M1", "DYNAMIC", "PER_BLOCK"],
            "V": ["HIF4", "DYNAMIC", ""],
            "P": ["FP4_E2M1", "DYNAMIC", "PER_TOKEN"],
        }
        merged_meta = {}
        AscendV1Saver.merge_fa_layer_states(merged_meta, {parent: rank_states})
        assert merged_meta[f"{parent}.quant_type"] == (
            "Q_FP8_PER_TENSOR_K_FP4_E2M1_PER_BLOCK_DYNAMIC_V_HIF4_DYNAMIC_P_FP4_E2M1_PER_TOKEN_DYNAMIC"
        )


@pytest.mark.parametrize(
    "handler",
    [
        AscendV1Saver.on_w4a4_hif4_dynamic_per_block,
        AscendV1Saver.on_w4a8_hif4_mxfp8_dynamic_per_block,
    ],
)
@pytest.mark.parametrize("bias", [None, torch.tensor([1.5, -2.25], dtype=torch.bfloat16)])
def test_hif4_linear_writes_current_bias_if_present(handler, bias):
    saver = _make_mock_saver()
    saver.json_writer.value_map = {}
    module = SimpleNamespace(
        weight=torch.ones(2, 64),
        bias=bias,
        weight_scale_factor=torch.ones(2, 1, 1, 1, 1),
        weight_scale_lv2=torch.ones(2, 1, 8, 1, 1),
        weight_scale_lv3=torch.ones(2, 1, 8, 2, 1),
    )
    handler(saver, "attn.to_v", module)
    assert saver.json_writer.value_map[WEIGHT_GROUP_SIZES_KEY] == {"attn.to_v": 64}
    written = {key: (label, value) for (key, label, value), _ in saver.write_tensor.call_args_list}
    if bias is None:
        assert "attn.to_v.bias" not in written
    else:
        label, actual = written["attn.to_v.bias"]
        assert label == "FLOAT"
        torch.testing.assert_close(actual, bias.float(), rtol=0, atol=0)


def test_group_conflict_preserves_existing_tensor_and_global_size(tmp_path):
    saver = AscendV1Saver(nn.Module(), AscendV1Config(save_directory=str(tmp_path)), _MinimalIModel(str(tmp_path)))
    weight = torch.ones(1, dtype=torch.int8)
    saver.write_quantized_weight("grouped.weight", "W8A8_DYNAMIC", weight, 64)
    saver.write_quantized_weight("proj.weight", "W8A8_DYNAMIC", weight, 0)
    saver.write_tensor("proj.group_size", "FLOAT", torch.ones(1))
    with patch.object(saver, "write_tensor") as write:
        with pytest.raises(SchemaValidateError, match="Conflicting weight group size"):
            saver.on_w8a8_dynamic_per_group("proj", MagicMock(group_size=32, weight=weight))
        write.assert_not_called()
    assert saver.json_writer.value_map["proj.group_size"] == "FLOAT"
    assert saver.json_writer.value_map[WEIGHT_GROUP_SIZES_KEY] == {"grouped": 64, "proj": 0}
    assert saver.group_size == 64


class TestW4A8MxfpPassthroughSave:
    def test_scale_only_split_preserves_global_size_without_registering_a_weight(self, tmp_path):
        saver = AscendV1Saver(nn.Module(), AscendV1Config(save_directory=str(tmp_path)), _MinimalIModel(str(tmp_path)))
        saver.group_size = 64
        key = "proj.weight_scale"
        module = qir.PackedW4A8MXDynamicPerBlockFakeQuantLinear(
            full_name=key, tensor_bindings={"weight_scale": TensorRef("weight_scale", key, "s0", "uint8", (1,))}
        )
        module._register_logical("weight_scale", torch.tensor([127], dtype=torch.uint8))
        saver.on_packed_w4a8_mx_dynamic_per_block(key, module)
        assert saver.json_writer.value_map == {key: "W4A8_MXFP"}
        assert saver.group_size == 32

    @patch("msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1.dist.is_initialized")
    def test_views_packed_int8_as_uint8_and_labels_w4a8_mxfp(self, mock_dist_init, tmp_path):
        mock_dist_init.return_value = False
        saver = AscendV1Saver(
            nn.Module(),
            AscendV1Config(save_directory=str(tmp_path)),
            _MinimalIModel(str(tmp_path)),
        )
        handler = saver.process_map[qir.PackedW4A8MXDynamicPerBlockFakeQuantLinear]
        assert handler.__func__ is AscendV1Saver.on_packed_w4a8_mx_dynamic_per_block

        weight = torch.tensor([-1, 2], dtype=torch.int8)
        module = qir.PackedW4A8MXDynamicPerBlockFakeQuantLinear(
            full_name="layers.0.experts.0.w1",
            tensor_bindings={
                "weight_packed": TensorRef("weight_packed", "layers.0.experts.0.w1.weight_packed", "s0", "int8", (2,)),
                "weight_scale": TensorRef("weight_scale", "layers.0.experts.0.w1.weight_scale", "s0", "uint8", (1,)),
                "group_size": TensorRef("group_size", "layers.0.experts.0.w1.group_size", "s0", "uint8", (1,)),
                "w_mx_finfo": TensorRef("w_mx_finfo", "layers.0.experts.0.w1.w_mx_finfo", "s0", "uint8", (1,)),
            },
            source_ir=SourceIR(kind=IRKind.W4A8_MXFP, source_format="mxfp4"),
        )
        group_tensor = torch.tensor([16], dtype=torch.uint8)
        reader = MagicMock()
        reader.load_tensors.return_value = {
            "layers.0.experts.0.w1.weight_packed": weight,
            "layers.0.experts.0.w1.weight_scale": torch.tensor([127], dtype=torch.uint8),
            "layers.0.experts.0.w1.group_size": group_tensor,
            "layers.0.experts.0.w1.w_mx_finfo": torch.tensor([7], dtype=torch.uint8),
        }
        module.lazy_init(reader)

        written = []
        saver.write_tensor = lambda name, desc, tensor: written.append((name, desc, tensor.detach().clone()))
        saver.on_packed_w4a8_mx_dynamic_per_block("layers.0.experts.0.w1", module)

        by_name = {name: (desc, tensor) for name, desc, tensor in written}
        assert by_name["layers.0.experts.0.w1.weight_packed"][0] == "W4A8_MXFP"
        saved_weight = by_name["layers.0.experts.0.w1.weight_packed"][1]
        assert saved_weight.dtype == torch.uint8
        assert torch.equal(saved_weight, weight.view(torch.uint8))
        assert "layers.0.experts.0.w1.weight" not in by_name
        assert by_name["layers.0.experts.0.w1.weight_scale"][1].dtype == torch.uint8
        label, saved_group_tensor = by_name["layers.0.experts.0.w1.group_size"]
        assert label == "W4A8_MXFP"
        torch.testing.assert_close(saved_group_tensor, group_tensor)
        torch.testing.assert_close(by_name["layers.0.experts.0.w1.w_mx_finfo"][1], torch.tensor([7], dtype=torch.uint8))

        scale_module = qir.PackedW4A8MXDynamicPerBlockFakeQuantLinear(
            full_name="layers.0.experts.1.w1",
            tensor_bindings={
                "weight": TensorRef("weight", "layers.0.experts.1.w1.weight", "s0", "int8", (2,)),
                "scale": TensorRef("scale", "layers.0.experts.1.w1.scale", "s0", "uint8", (1,)),
            },
            source_ir=SourceIR(kind=IRKind.W4A8_MXFP, source_format="mxfp4"),
        )
        scale_module._register_logical("weight", weight)
        scale_module._register_logical("scale", torch.tensor([127], dtype=torch.uint8))
        written.clear()
        saver.on_packed_w4a8_mx_dynamic_per_block("layers.0.experts.1.w1", scale_module)
        names = {name for name, _, _ in written}
        assert "layers.0.experts.1.w1.scale" in names
        assert "layers.0.experts.1.w1.weight_scale" not in names

        assert saver.model_quant_type == "W4A8_MXFP"
        assert saver.group_size == 32
        assert saver.json_writer.value_map[WEIGHT_GROUP_SIZES_KEY] == {
            "layers.0.experts.0.w1": 32,
            "layers.0.experts.1.w1": 32,
        }


def _make_kv_mock_saver():
    """创建一个跳过 __init__ 的 mock saver，注入 KV cache 保存相关属性。"""
    with patch.object(AscendV1Saver, '__init__', return_value=None):
        saver = AscendV1Saver(model=None, config=None, adapter=None)
    saver.write_tensor = MagicMock()
    saver.json_writer = MagicMock()
    saver.json_append = {}
    saver._per_layer_kv_schemes = {}
    return saver


def _make_kv_ir(dtype, scope, scale=None):
    """根据 dtype/scope 创建对应的动态缓存伪量化 IR。"""
    if scale is None:
        scale = torch.ones(4, dtype=torch.float32)
    qconfig = QConfig(dtype=dtype, scope=scope, symmetric=True, method="minmax")
    q_param = QParam(scheme=qconfig.to_scheme(), ext={"scale": scale})
    return AutoFakeQuantDynamicCache.create(q_param)


class TestOnDynamicCacheFp8PerChannel:
    """FP8 per_channel 静态保存"""

    def test_static_writes_k_and_v_scale(self):
        saver = _make_kv_mock_saver()
        k_ir = _make_kv_ir(QDType.FP8_E4M3, QScope.PER_CHANNEL)
        v_ir = _make_kv_ir(QDType.FP8_E4M3, QScope.PER_CHANNEL)
        saver.on_dynamic_cache_fp8_per_channel("model.layers.0.self_attn.key_states", k_ir)
        saver.on_dynamic_cache_fp8_per_channel("model.layers.0.self_attn.value_states", v_ir)
        calls = [c[0][:2] for c in saver.write_tensor.call_args_list]
        assert ("model.layers.0.self_attn.k_proj.k_scale", "FP8_PER_CHANNEL") in calls
        assert ("model.layers.0.self_attn.v_proj.v_scale", "FP8_PER_CHANNEL") in calls

    def test_dynamic_writes_no_scale(self):
        saver = _make_kv_mock_saver()
        k_ir = _make_kv_ir(QDType.FP8_E4M3, QScope.PER_TOKEN)
        v_ir = _make_kv_ir(QDType.FP8_E4M3, QScope.PER_TOKEN)
        saver.on_dynamic_cache_fp8_per_channel("model.layers.0.self_attn.key_states", k_ir)
        saver.on_dynamic_cache_fp8_per_channel("model.layers.0.self_attn.value_states", v_ir)
        saver.write_tensor.assert_not_called()
        saver.json_writer.write.assert_any_call("model.layers.0.self_attn.quant_type", "KV_FP8_PER_TOKEN")


class TestOnDynamicCacheFP4PerChannel:
    """FP4_E2M1 per_channel 静态保存"""

    def test_static_writes_k_and_v_scale(self):
        saver = _make_kv_mock_saver()
        k_ir = _make_kv_ir(QDType.FP4_E2M1, QScope.PER_CHANNEL)
        v_ir = _make_kv_ir(QDType.FP4_E2M1, QScope.PER_CHANNEL)
        saver.on_dynamic_cache_fp4_per_channel("model.layers.0.self_attn.key_states", k_ir)
        saver.on_dynamic_cache_fp4_per_channel("model.layers.0.self_attn.value_states", v_ir)
        calls = [c[0][:2] for c in saver.write_tensor.call_args_list]
        assert ("model.layers.0.self_attn.k_proj.k_scale", "FP4_E2M1_PER_CHANNEL") in calls
        assert ("model.layers.0.self_attn.v_proj.v_scale", "FP4_E2M1_PER_CHANNEL") in calls

    def test_dynamic_writes_no_scale(self):
        saver = _make_kv_mock_saver()
        k_ir = _make_kv_ir(QDType.FP4_E2M1, QScope.PER_TOKEN)
        v_ir = _make_kv_ir(QDType.FP4_E2M1, QScope.PER_TOKEN)
        saver.on_dynamic_cache_fp4_per_channel("model.layers.0.self_attn.key_states", k_ir)
        saver.on_dynamic_cache_fp4_per_channel("model.layers.0.self_attn.value_states", v_ir)
        saver.write_tensor.assert_not_called()
        saver.json_writer.write.assert_any_call("model.layers.0.self_attn.quant_type", "KV_FP4_E2M1_PER_TOKEN")


class TestOnDynamicCacheC8:
    """INT8 per_channel 静态保存"""

    def test_c8_writes_scale_and_offset(self):
        saver = _make_kv_mock_saver()
        cache = SimpleNamespace(kv_cache_scale=torch.ones(2), kv_cache_offset=torch.zeros(2))
        saver.on_dynamic_cache_int8_per_channel("model.layers.0.self_attn.key_states", cache)
        calls = [c[0][:2] for c in saver.write_tensor.call_args_list]
        assert ("model.layers.0.self_attn.k_proj.kv_cache_scale", "INT8_PER_CHANNEL") in calls
        assert ("model.layers.0.self_attn.k_proj.kv_cache_offset", "INT8_PER_CHANNEL") in calls


class TestUpdateKvCacheType:
    """update_kv_cache_type 写入 per-layer quant_type + 全局 C8"""

    def test_update_writes_kv_quant_type(self):
        saver = _make_kv_mock_saver()
        module = SimpleNamespace(x_q_scheme=SimpleNamespace(dtype=QDType.MXFP8, scope=QScope.PER_TOKEN))
        saver.update_kv_cache_type("model.layers.0.self_attn.key_states", module)
        saver.json_writer.write.assert_any_call("model.layers.0.self_attn.quant_type", "K_MXFP8_PER_TOKEN")

    def test_update_unknown_branch_skips(self):
        saver = _make_kv_mock_saver()
        module = SimpleNamespace(x_q_scheme=SimpleNamespace(dtype=QDType.MXFP8, scope=QScope.PER_TOKEN))
        saver.update_kv_cache_type("model.layers.0.self_attn.query", module)
        saver.json_writer.write.assert_not_called()

    def test_update_missing_scheme_skips(self):
        saver = _make_kv_mock_saver()
        module = SimpleNamespace()
        saver.update_kv_cache_type("model.layers.0.self_attn.key_states", module)
        saver.json_writer.write.assert_not_called()
