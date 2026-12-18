# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodelslim is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise the mixed YAML with FlexSmooth, PRQuant and Attention MXFP8."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.task.quant.llm.config import ModelslimV1TaskConfig
from msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1 import AscendV1Config, AscendV1Saver
from msmodelslim.core.quantization_schema import (
    W4A4MXDynamicPerBlockFakeQuantLinear,
    W8A8MXDynamicPerBlockFakeQuantLinear,
)
from msmodelslim.core.quantization_schema.prquant import W4A4MXPRQuantLinear
from msmodelslim.core.quantization_schema.activation import FakeQuantActivationPerBlock
from msmodelslim.model import IModel
from msmodelslim.core.quantization_algorithm.base import AutoSessionProcessor
from msmodelslim.core.quantization_algorithm.prquant import PRQuantProcessorConfig
from msmodelslim.utils.exception import SchemaValidateError


class Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(32, 64, bias=False)
        self.up_proj = nn.Linear(32, 64, bias=False)
        self.down_proj = nn.Linear(64, 32, bias=False)

    def forward(self, x):
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(self.self_attn, name, nn.Linear(32, 32, bias=False))
        self.mlp = nn.Module()
        self.mlp.experts = nn.ModuleList([Expert(), Expert()])

    def forward(self, x):
        a = self.self_attn
        x = x + a.o_proj(a.q_proj(x) + a.k_proj(x) + a.v_proj(x))
        return x + sum(expert(x) for expert in self.mlp.experts)


class Adapter(IModel):
    def __init__(self, path):
        self.path = path

    model_type = property(lambda self: "Qwen3-30B-A3B")
    model_path = property(lambda self: self.path)
    trust_remote_code = property(lambda self: False)


def test_mixed_yaml_processor_and_export(tmp_path, qwen3_moe_adapter, decoder_model):
    torch.manual_seed(42)
    root = Path(__file__).resolve().parents[5]
    config_path = root / "lab_practice/qwen3_moe/qwen3-30b-a3b-prquant-w4a4.yaml"
    spec = ModelslimV1TaskConfig.model_validate(yaml.safe_load(config_path.read_text())["spec"])
    assert [config.type for config in spec.process] == ["flex_smooth_quant", "prquant", "linear_quant"]
    prquant_config = spec.process[1]
    assert isinstance(prquant_config, PRQuantProcessorConfig)
    assert prquant_config.top_n == 128
    assert spec.save[0].type == "ascendv1_saver"

    layer = Layer()
    model = decoder_model(layer)
    model_adapter = qwen3_moe_adapter(SimpleNamespace(num_hidden_layers=1, num_experts=2))
    expected_q2_shapes = [
        (expert.down_proj.out_features, min(prquant_config.top_n, expert.down_proj.in_features))
        for expert in layer.mlp.experts
    ]
    inputs = torch.randn(4, 32)
    request = BatchProcessRequest(name="model.layers.0", module=layer, datas=[((inputs,), {})])
    expert_down = layer.mlp.experts[0].down_proj
    original_weight = expert_down.weight.detach().clone()
    for config in spec.process:
        processor = AutoSessionProcessor.from_config(model, config, adapter=model_adapter)
        processor.pre_run()
        processor.preprocess(request)
        processor.process(request)
        processor.postprocess(request)
        if config.type == "flex_smooth_quant":
            assert not torch.equal(expert_down.weight, original_weight)

    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        module = getattr(layer.self_attn, name)
        assert isinstance(module, W8A8MXDynamicPerBlockFakeQuantLinear)
        assert module.w_scheme.dtype.value == "mxfp8"
        assert module.x_scheme.dtype.value == "mxfp8"
    for expert, expected_q2_shape in zip(layer.mlp.experts, expected_q2_shapes):
        assert isinstance(expert.gate_proj, W4A4MXDynamicPerBlockFakeQuantLinear)
        assert isinstance(expert.up_proj, W4A4MXDynamicPerBlockFakeQuantLinear)
        assert isinstance(expert.down_proj, W4A4MXPRQuantLinear)
        assert isinstance(expert.down_proj.input_quantizer, FakeQuantActivationPerBlock)
        assert expert.down_proj.q2_weight.shape == expected_q2_shape
    output = layer(inputs)
    assert output.dtype == inputs.dtype
    assert torch.isfinite(output).all()
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "config.json").write_text('{"model_type":"qwen3_moe"}')
    out = tmp_path / "output"
    saver = AscendV1Saver(model, AscendV1Config(save_directory=str(out)), Adapter(input_dir))
    saver.post_run()
    desc = json.loads((out / "quant_model_description.json").read_text())
    down_prefix = "model.layers.0.mlp.experts.0.down_proj"
    for index in range(len(expected_q2_shapes)):
        key = f"model.layers.0.mlp.experts.{index}.down_proj.residual_width"
        assert desc[key] == "W4A4_MXFP4_PRQUANT"
    assert desc["model.layers.0.self_attn.q_proj.weight"] == "W8A8_MXFP8"
    assert desc["model.layers.0.mlp.experts.0.gate_proj.weight"] == "W4A4_MXFP4"
    assert desc[down_prefix + ".q1_weight"] == "W4A4_MXFP4_PRQUANT"
    assert desc[down_prefix + ".q2_weight"] == "W4A4_MXFP4_PRQUANT"


def test_prquant_rejects_an_explicit_activation_quantization_mode():
    with pytest.raises(SchemaValidateError, match="act_dtype"):
        PRQuantProcessorConfig(act_dtype="int4")
