# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""Qwen4 QSA 的 OSCAR 旋转及 FA3 挂点。"""

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.quantization_algorithm.oscar.processor import OscarProcessor, OscarProcessorConfig
from msmodelslim.core.quantization_algorithm.quant.fa3 import FA3QuantProcessor, FA3QuantProcessorConfig
from msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1 import (
    ASCENDV1_DESC_JSON_NAME,
    ASCENDV1_SAFETENSORS_NAME,
    AscendV1Config,
    AscendV1Saver,
)
from msmodelslim.core.quantizer.base import QConfig
from msmodelslim.model.base import BaseModelAdapter
from msmodelslim.model.qwen4_exp_flash_next.model_adapter import Qwen4ExpFlashNextModelAdapter


@pytest.fixture(name="adapter")
def _adapter():
    # 仅使用适配器的结构分析和注入方法，无需加载 checkpoint。
    return object.__new__(Qwen4ExpFlashNextModelAdapter)


# 适配器从 attention.forward 所在模块查找以下三个符号。
ALL_ATTENTION_FUNCTIONS = SimpleNamespace(get_interface=lambda name, fallback: fallback)


def apply_rotary_pos_emb(query, key, cos, sin):
    # 非恒等变换使测试能区分 RoPE 与 OSCAR 的先后顺序。
    return query.roll(1, -1), key.roll(1, -1)


def eager_attention_forward(module, query, key, value, attention_mask, scaling, **kwargs):
    scores = (query @ key.transpose(-2, -1)) * scaling + attention_mask
    weights = scores.softmax(dim=-1)
    return (weights @ value).transpose(1, 2), weights


class Qwen4ExpTextQSAIndexer(nn.Module):
    def forward(self, hidden_states, position_embeddings, attention_mask, past_key_values):
        return torch.ones_like(attention_mask, dtype=torch.bool)


class Qwen4ExpTextAttention(nn.Module):
    """两个 Q 头共享一个 KV 头，保留逐通道 gate。"""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(_attn_implementation="eager")
        self.head_dim = 4
        self.scaling = self.head_dim**-0.5
        self.q_proj = nn.Linear(8, 16, bias=False)
        self.k_proj = nn.Linear(8, 4, bias=False)
        self.v_proj = nn.Linear(8, 4, bias=False)
        self.o_proj = nn.Linear(8, 8, bias=False)
        self.q_norm = nn.Identity()
        self.k_norm = nn.Identity()
        self.indexer = Qwen4ExpTextQSAIndexer()

    def forward(self, *args, **kwargs):
        raise AssertionError("Expected the adapter to patch attention.forward")


def test_oscar_excludes_mtp_and_respects_layer_filter(adapter):
    root = nn.Module()
    root.self_attn = Qwen4ExpTextAttention()
    root.mtp = nn.Module()
    root.mtp.self_attn = Qwen4ExpTextAttention()
    assert list(adapter.get_oscar_info(root)) == ["self_attn"]
    adapter.inject_oscar_placeholders("", root, lambda name: False)
    assert "forward" not in vars(root.self_attn)
    adapter.inject_oscar_placeholders("", root, lambda name: True)
    assert not any(hasattr(root.self_attn, slot) for slot in ("fa_q", "fa_k", "fa_v"))
    assert "forward" not in vars(root.mtp.self_attn)
    assert not hasattr(root.mtp.self_attn, "q_rot")


def test_repeated_injection_preserves_forward_and_installed_fa3_module(adapter):
    layer = nn.Module()
    layer.self_attn = Qwen4ExpTextAttention()
    installed = nn.Identity()
    layer.self_attn.add_module("fa_k", installed)
    adapter.get_oscar_info(layer, prefix="layer")
    adapter.inject_oscar_placeholders("layer", layer, lambda name: True)
    original_forward = layer.self_attn.forward
    adapter.inject_fa3_placeholders("layer", layer, lambda name: True)
    assert layer.self_attn.forward == original_forward
    assert layer.self_attn.fa_k is installed


@torch.no_grad()
def test_oscar_calibration_preserves_attention_and_rotates_fa3_inputs(adapter):
    model = nn.Module()
    model.layer = nn.Module()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        attn = model.layer.self_attn = Qwen4ExpTextAttention().eval()
        hidden = torch.randn(1, 5, 8)
    request = BatchProcessRequest(name="layer", module=model.layer)
    processor = OscarProcessor(model, OscarProcessorConfig(), adapter)
    processor.preprocess(request)
    positions = (torch.zeros(1, 5, 4), torch.zeros(1, 5, 4))
    mask = torch.zeros(1, 1, 5, 5)
    baseline, _ = attn(hidden, positions, mask)
    processor.postprocess(request)

    adapter.inject_fa3_placeholders("layer", model.layer, lambda name: name == "layer.self_attn")
    seen = {}
    for name in ("fa_k", "fa_v"):
        getattr(attn, name).register_forward_pre_hook(
            lambda module, args, key=name: seen.update({key: args[0].clone()})
        )
    rotated, _ = attn(hidden, positions, mask)
    torch.testing.assert_close(rotated, baseline, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(seen["fa_k"], attn.k_rot(attn.k_proj(hidden).unsqueeze(1).roll(1, -1)))
    torch.testing.assert_close(seen["fa_v"], attn.v_rot(attn.v_proj(hidden).unsqueeze(1)))

    matrices = {}

    def record_tensor(name, label, tensor):
        assert label == "FLOAT"
        matrices[name] = tensor

    saver = SimpleNamespace(write_tensor=record_tensor)
    for name in ("q_rot", "k_rot", "v_rot", "o_rot"):
        rotation = getattr(attn, name)
        AscendV1Saver.on_online_rotation_wrapper(saver, name, rotation)
    torch.testing.assert_close(matrices["q_rot"], matrices["k_rot"])
    torch.testing.assert_close(matrices["o_rot"], matrices["v_rot"].T)
    for matrix in matrices.values():
        torch.testing.assert_close(matrix @ matrix.T, torch.eye(4), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("indexer_first", [True, False], ids=["indexer-first", "attention-first"])
def test_oscar_keeps_fa3_branch_configs_independent(adapter, tmp_path, indexer_first):
    model = nn.Module()
    model.layer = nn.Module()
    model.layer.self_attn = Qwen4ExpTextAttention()
    request = BatchProcessRequest(name="layer", module=model.layer)
    adapter.get_oscar_info(model.layer, prefix="layer")
    adapter.inject_oscar_placeholders("layer", model.layer, lambda name: True)

    dynamic = QConfig(dtype="mxfp4", scope="per_block", method="minmax", symmetric=True)
    static = QConfig(dtype="mxfp4", scope="per_channel", method="minmax", symmetric=True)
    attention = FA3QuantProcessorConfig(
        include=["*self_attn*"], exclude=["*indexer*"], details={"fa_q": dynamic, "fa_k": dynamic, "fa_v": static}
    )
    indexer = FA3QuantProcessorConfig(
        include=["*indexer*"], qconfig=QConfig(dtype="fp8_e4m3", scope="per_token", method="minmax", symmetric=True)
    )
    configs = (indexer, attention) if indexer_first else (attention, indexer)
    for config in configs:
        processor = FA3QuantProcessor(model, config, adapter)
        processor.preprocess(request)
        if config is attention:
            model.layer.self_attn.fa_v(torch.tensor([[[[1.0, 2.0, 4.0, 0.5]]]]))
        processor.postprocess(request)

    source, output = tmp_path / "source", tmp_path / "export"
    source.mkdir()
    output.mkdir()
    saver = AscendV1Saver(
        model, AscendV1Config(save_directory=str(output), part_file_size=0), BaseModelAdapter("QSA", source)
    )
    saver.postprocess(BatchProcessRequest(name="", module=model))
    saver.post_run()
    desc = json.loads((output / ASCENDV1_DESC_JSON_NAME).read_text(encoding="utf-8"))
    tensors = load_file(str(output / ASCENDV1_SAFETENSORS_NAME))
    assert desc["layer.self_attn.indexer.quant_type"] == "QK_FP8_DYNAMIC"
    assert desc["layer.self_attn.quant_type"] == "QK_MXFP4_DYNAMIC_V_MXFP4_PER_CHANNEL"
    expected = torch.tensor([[125], [126], [127], [124]], dtype=torch.uint8)
    torch.testing.assert_close(tensors["layer.self_attn.fa_v.scale"], expected)
    torch.testing.assert_close(tensors["layer.self_attn.fa_v.offset"], torch.zeros_like(expected))
