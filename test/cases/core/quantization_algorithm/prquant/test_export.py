# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodelslim is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import copy
import json

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn
from transformers.models.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.dtype_ops.common import unpack_e8m0
from msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1 import AscendV1Config, AscendV1Saver
from msmodelslim.core.quantization_schema import W4A4MXDynamicPerBlockFakeQuantLinear
from msmodelslim.core.quantization_schema.non_fusion_smooth_quant_ir import NonFusionSmoothQuantHookIR
from msmodelslim.core.quantization_schema.prquant import W4A4MXPRQuantLinear
from msmodelslim.core.quantization_schema.prquant import PRQUANT_WEIGHT_SCHEME
from msmodelslim.model import IModel
from msmodelslim.core.quantization_algorithm.prquant import PRQuantProcessor, PRQuantProcessorConfig
from msmodelslim.core.quantization_algorithm.prquant.quant import quantize_weight


class Adapter(IModel):
    def __init__(self, path):
        self.path = path

    model_type = property(lambda self: "Qwen3-30B-A3B")
    model_path = property(lambda self: self.path)
    trust_remote_code = property(lambda self: False)


def make_qwen3_moe_block(config, dtype=torch.float32):
    block = Qwen3MoeSparseMoeBlock(config).eval()
    generator = torch.Generator().manual_seed(10)
    with torch.no_grad():
        for param in block.parameters():
            param.uniform_(-0.1, 0.1, generator=generator)
    return block.to(dtype)


def unpack_weight(packed, shape):
    low, high = packed & 15, (packed >> 4) & 15
    codes = torch.stack((low, high), dim=-1).flatten(-2)
    rows, columns = shape
    codes = codes[:rows, :columns]
    values = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    return values[(codes & 7).long()] * torch.where((codes & 8).bool(), -1.0, 1.0)


@pytest.mark.parametrize("top_n", [0, 5])
def test_real_writer_roundtrip(tmp_path, top_n, up_down_adapter):
    torch.manual_seed(10)

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(8, 35, bias=True)
            self.up_proj = nn.Linear(8, 35, bias=True)
            self.down_proj = nn.Linear(35, 8, bias=True)

    model = MLP()
    config = PRQuantProcessorConfig(top_n=top_n)
    processor = PRQuantProcessor(model, config, adapter=up_down_adapter("gate_proj", "up_proj", "down_proj"))
    request = BatchProcessRequest(name="", module=model, datas=[])
    processor.preprocess(request)
    processor.process(request)
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "config.json").write_text('{"model_type":"qwen3_moe"}')
    output_dir = tmp_path / "output"
    saver = AscendV1Saver(model, AscendV1Config(save_directory=str(output_dir), part_file_size=1), Adapter(input_dir))
    saver.post_run()
    desc = json.loads((output_dir / "quant_model_description.json").read_text())
    assert desc["model_quant_type"] == "W4A4_MXFP4_PRQUANT"
    assert "down_proj.residual_indices" not in desc
    index = json.loads((output_dir / "quant_model_weights.safetensors.index.json").read_text())
    records = {}
    for shard in set(index["weight_map"].values()):
        records.update(load_file(str(output_dir / shard)))
    assert set(records) == set(index["weight_map"])
    assert "prquant" not in desc["metadata"]
    assert desc["down_proj.residual_width"] == "W4A4_MXFP4_PRQUANT"
    width = records["down_proj.residual_width"]
    torch.testing.assert_close(width, torch.tensor(top_n, dtype=torch.int64))
    input_width = 35
    residual_width = width.item()
    block_size = PRQUANT_WEIGHT_SCHEME.dtype.mx_finfo.block_size
    down = model.down_proj
    branch_data = {}
    for branch in ("q1", "q2"):
        weight_key, scale_key = f"down_proj.{branch}_weight", f"down_proj.{branch}_scale"
        assert f"down_proj.{branch}_offset" not in records
        rows = records["down_proj.q1_weight"].shape[0]
        columns = input_width if branch == "q1" else residual_width
        if columns == 0:
            assert weight_key not in records
            assert scale_key not in records
            branch_data[f"{branch}_weight"] = torch.empty((rows, columns))
            branch_data[f"{branch}_scale"] = torch.empty(0)
            continue
        assert desc[weight_key] == "W4A4_MXFP4_PRQUANT"
        assert desc[scale_key] == "W4A4_MXFP4_PRQUANT"
        packed = records[weight_key]
        assert packed.dtype == torch.uint8
        assert packed.shape == (rows, (columns + 1) // 2)
        if columns % 2:
            assert torch.count_nonzero(packed[:, -1] >> 4) == 0
        value = unpack_weight(packed, (rows, columns))
        assert records[scale_key].dtype == torch.uint8
        scales = unpack_e8m0(records[scale_key])
        assert scales.shape == (rows, (columns + block_size - 1) // block_size)
        torch.testing.assert_close(value, getattr(down, f"{branch}_weight"), rtol=0, atol=0)
        torch.testing.assert_close(scales, getattr(down, f"{branch}_scale"), rtol=0, atol=0)
        branch_data[f"{branch}_weight"] = value
        branch_data[f"{branch}_scale"] = scales
    assert "down_proj.residual_indices" not in records
    residual_indices = torch.arange(input_width - residual_width, input_width, dtype=torch.int64)
    restored = W4A4MXPRQuantLinear(
        q1_weight=branch_data["q1_weight"],
        q1_scale=branch_data["q1_scale"],
        q2_weight=branch_data["q2_weight"],
        q2_scale=branch_data["q2_scale"],
        residual_indices=residual_indices,
        bias=records["down_proj.bias"],
    )
    inputs = torch.randn(3, input_width)
    torch.testing.assert_close(restored(inputs), down(inputs), rtol=0, atol=0)
    assert "down_proj.weight" not in records


def test_expanded_export_matches_dual_branch_and_uses_standard_mxfp4(tmp_path, qwen3_dense_adapter, decoder_model):
    torch.manual_seed(10)
    top_n = 32

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(8, 64, bias=True)
            self.up_proj = nn.Linear(8, 64, bias=True)
            self.down_proj = nn.Linear(64, 8, bias=True)

        def forward(self, x):
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    initial = MLP()
    inputs = torch.randn(2, 3, 8)
    qwen3_dense_adapter.config.intermediate_size = 64
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    source_config = input_dir / "config.json"
    source_contents = b'{"model_type":"qwen3","intermediate_size":64,"hidden_size":8}\n'
    source_config.write_bytes(source_contents)
    output_dir = tmp_path / "output"
    prefix = "model.layers.0.mlp"
    mlps = {}

    for export_mode in ("dual_branch", "expanded"):
        mlp = copy.deepcopy(initial)
        layer = nn.Module()
        layer.mlp = mlp
        model = decoder_model(layer)
        model.tie_weights = lambda: None
        config = PRQuantProcessorConfig(top_n=top_n, export_mode=export_mode)
        processor = PRQuantProcessor(model, config, adapter=qwen3_dense_adapter)
        request = BatchProcessRequest(name=prefix, module=mlp, datas=[((inputs,), {})])
        processor.pre_run()
        processor.preprocess(request)
        processor.process(request)
        processor.postprocess(request)
        mlps[export_mode] = mlp
        if export_mode == "expanded":
            saver = AscendV1Saver(
                model, AscendV1Config(save_directory=str(output_dir), part_file_size=1), Adapter(input_dir)
            )
            saver.postprocess(request)
            processor.post_run()
            saver.post_run()
        else:
            processor.post_run()

    separate = mlps["dual_branch"]
    expanded = mlps["expanded"]
    torch.testing.assert_close(expanded(inputs), separate(inputs))
    torch.testing.assert_close(expanded.down_proj.bias, separate.down_proj.bias)
    q1, q2 = separate.down_proj.q1_weight, separate.down_proj.q2_weight
    expected_down_weight = torch.cat((q1, q2), dim=1)
    torch.testing.assert_close(expanded.down_proj.weight, expected_down_weight, check_dtype=False)
    scales = (separate.down_proj.q1_scale, separate.down_proj.q2_scale)
    torch.testing.assert_close(expanded.down_proj.weight_scale.squeeze(-1), torch.cat(scales, dim=1))

    for name in ("gate_proj", "up_proj"):
        original = getattr(separate, name)
        enlarged = getattr(expanded, name)
        for field in ("weight", "weight_scale", "bias"):
            values = getattr(original, field)
            expected = torch.cat((values, values[-top_n:]), dim=0)
            torch.testing.assert_close(getattr(enlarged, field), expected, rtol=0, atol=0)

    assert source_config.read_bytes() == source_contents
    assert qwen3_dense_adapter.config.intermediate_size == 64
    saved_config = json.loads((output_dir / "config.json").read_text())
    assert saved_config == {"model_type": "qwen3", "intermediate_size": 64 + top_n, "hidden_size": 8}
    desc = json.loads((output_dir / "quant_model_description.json").read_text())
    assert desc["model_quant_type"] == "W4A4_MXFP4"
    index = json.loads((output_dir / "quant_model_weights.safetensors.index.json").read_text())
    records = {}
    for shard in set(index["weight_map"].values()):
        records.update(load_file(str(output_dir / shard)))
    assert set(records) == {
        f"{prefix}.{projection}.{suffix}"
        for projection in ("gate_proj", "up_proj", "down_proj")
        for suffix in ("weight", "weight_scale", "bias")
    }
    for projection in ("gate_proj", "up_proj", "down_proj"):
        assert desc[f"{prefix}.{projection}.weight"] == "W4A4_MXFP4"
        assert desc[f"{prefix}.{projection}.weight_scale"] == "W4A4_MXFP4"

    down_proj = expanded.down_proj
    packed = records[f"{prefix}.down_proj.weight"]
    rows, columns = down_proj.weight.shape
    assert packed.dtype == torch.uint8
    assert packed.shape == (rows, columns // 2)
    torch.testing.assert_close(unpack_weight(packed, (rows, columns)), down_proj.weight, rtol=0, atol=0)
    encoded_scale = (down_proj.weight_scale.squeeze(-1) + 127).to(torch.uint8)
    torch.testing.assert_close(records[f"{prefix}.down_proj.weight_scale"], encoded_scale, rtol=0, atol=0)
    torch.testing.assert_close(records[f"{prefix}.down_proj.bias"], down_proj.bias, rtol=0, atol=0)


@pytest.mark.parametrize(("dominant_channel", "with_smoothing"), [(0, True), (3, False)])
def test_non_fused_export_roundtrip(tmp_path, dominant_channel, with_smoothing, non_fusion_adapter):
    model = nn.Sequential(nn.Linear(4, 1, bias=False))
    smooth_scale = torch.tensor([2.0, 2.0, 3.0, 4.0]) if with_smoothing else torch.ones(4)
    with torch.no_grad():
        model[0].weight.fill_(1.0)
        model[0].weight[0, dominant_channel] = 13.0
        model[0].weight.mul_(smooth_scale)
    if with_smoothing:
        hook = NonFusionSmoothQuantHookIR(smooth_scale)
        hook.set_hook_handle(model[0].register_forward_pre_hook(hook))
    inputs = torch.tensor([[4.0, 1.0, 9.0, 16.0], [-2.0, 4.0, -4.0, 1.0]])
    config = PRQuantProcessorConfig(top_n=1)
    processor = PRQuantProcessor(model, config, adapter=non_fusion_adapter("0"))
    request = BatchProcessRequest(name="", module=model, datas=[])
    processor.preprocess(request)
    processor.process(request)
    expected = model(inputs).detach()

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "config.json").write_text('{"model_type":"qwen3_moe"}')
    output_dir = tmp_path / "output"
    saver = AscendV1Saver(model, AscendV1Config(save_directory=str(output_dir), part_file_size=1), Adapter(input_dir))
    saver.postprocess(request)
    saver.post_run()

    desc = json.loads((output_dir / "quant_model_description.json").read_text())
    assert desc["0.linear.residual_width"] == "W4A4_MXFP4_PRQUANT"
    index = json.loads((output_dir / "quant_model_weights.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    records = {}
    for shard in set(weight_map.values()):
        records.update(load_file(str(output_dir / shard)))

    scales = records["0.div.mul_scale"]
    torch.testing.assert_close(scales, smooth_scale.reciprocal())
    transformed = inputs * scales
    permutation_key = "0.input_permutation"
    expected_keys = {
        "0.div.mul_scale",
        "0.linear.q1_weight",
        "0.linear.q1_scale",
        "0.linear.q2_weight",
        "0.linear.q2_scale",
        "0.linear.residual_width",
    }
    width = records["0.linear.residual_width"]
    torch.testing.assert_close(width, torch.tensor(1, dtype=torch.int64))
    input_width = inputs.shape[-1]
    residual_width = width.item()
    rows = records["0.linear.q1_weight"].shape[0]
    if dominant_channel == 0:
        expected_keys.add(permutation_key)
        assert desc[permutation_key] == "W4A4_MXFP4_PRQUANT"
        permutation = records[permutation_key]
        torch.testing.assert_close(permutation, torch.tensor([1, 2, 3, 0], dtype=torch.int64))
        transformed = transformed.index_select(-1, permutation)
    else:
        assert permutation_key not in desc
    assert set(records) == set(weight_map) == expected_keys

    residual_indices = torch.arange(input_width - residual_width, input_width, dtype=torch.int64)
    restored = W4A4MXPRQuantLinear(
        q1_weight=unpack_weight(records["0.linear.q1_weight"], (rows, input_width)),
        q1_scale=unpack_e8m0(records["0.linear.q1_scale"]),
        q2_weight=unpack_weight(records["0.linear.q2_weight"], (rows, residual_width)),
        q2_scale=unpack_e8m0(records["0.linear.q2_scale"]),
        residual_indices=residual_indices,
        bias=None,
    )
    torch.testing.assert_close(restored(transformed), expected, rtol=0, atol=0)
    torch.testing.assert_close(model(inputs), expected, rtol=0, atol=0)


def test_prquant_quantizes_selected_native_moe_expert(qwen3_moe_adapter, decoder_model):
    dtype = torch.bfloat16
    config = Qwen3MoeConfig(
        hidden_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=1,
        num_experts=4,
        num_experts_per_tok=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    layer = nn.Module()
    layer.mlp = make_qwen3_moe_block(config, dtype)
    experts = layer.mlp.experts
    assert isinstance(experts, nn.ModuleList)
    router = layer.mlp.gate
    unselected = [expert.down_proj for expert in list(experts)[1:]]
    model = decoder_model(layer)
    processor = PRQuantProcessor(
        model,
        PRQuantProcessorConfig(
            include=["model.layers.0.mlp.experts.0.down_proj"],
            top_n=4,
        ),
        adapter=qwen3_moe_adapter(config),
    )
    inputs = torch.randn(2, 3, 32, dtype=dtype)
    request = BatchProcessRequest(name="model.layers.0.mlp", module=layer.mlp, datas=[((inputs,), {})])
    processor.preprocess(request)
    processor.process(request)
    assert layer.mlp.experts is experts
    assert layer.mlp.gate is router
    assert processor._processed == 1
    assert isinstance(experts[0].down_proj, W4A4MXPRQuantLinear)
    assert [expert.down_proj for expert in list(experts)[1:]] == unselected
    with torch.autocast("cpu", dtype=dtype):
        output = layer.mlp(inputs)
    if isinstance(output, tuple):
        output = output[0]
    assert torch.isfinite(output).all()


def test_expanded_moe_export_updates_routed_width_only(tmp_path, qwen3_moe_adapter, decoder_model):
    config = Qwen3MoeConfig(
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        mlp_only_layers=[0],
        num_experts=2,
        num_experts_per_tok=1,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    dense = nn.Module()
    dense.mlp = nn.Module()
    dense.mlp.gate_proj = nn.Linear(32, 64, bias=False)
    dense.mlp.up_proj = nn.Linear(32, 64, bias=False)
    dense.mlp.down_proj = nn.Linear(64, 32, bias=False)
    sparse = nn.Module()
    sparse.mlp = make_qwen3_moe_block(config)
    model = decoder_model(dense)
    model.model.layers.append(sparse)
    model.tie_weights = lambda: None
    processor = PRQuantProcessor(
        model,
        PRQuantProcessorConfig(include=["*.experts.*.down_proj"], top_n=32, export_mode="expanded"),
        adapter=qwen3_moe_adapter(config),
    )
    inputs = torch.randn(2, 3, 32)
    request = BatchProcessRequest(name="model.layers.1.mlp", module=sparse.mlp, datas=[((inputs,), {})])
    processor.pre_run()
    processor.preprocess(request)
    processor.process(request)
    processor.postprocess(request)
    processor.post_run()

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    config.save_pretrained(input_dir)
    output_dir = tmp_path / "output"
    saver = AscendV1Saver(model, AscendV1Config(save_directory=str(output_dir)), Adapter(input_dir))
    saver.post_run()
    saved_config = json.loads((output_dir / "config.json").read_text())
    assert saved_config["moe_intermediate_size"] == 64
    assert saved_config["intermediate_size"] == 64
    assert config.moe_intermediate_size == 32
    assert isinstance(dense.mlp.down_proj, nn.Linear)
    for expert in sparse.mlp.experts:
        assert expert.gate_proj.weight.shape == expert.up_proj.weight.shape == (64, 32)
        assert expert.down_proj.weight.shape == (32, 64)
        assert isinstance(expert.down_proj, W4A4MXDynamicPerBlockFakeQuantLinear)
    output = sparse.mlp(inputs)
    if isinstance(output, tuple):
        output = output[0]
    assert output.shape == inputs.shape
    assert torch.isfinite(output).all()


def test_a4_residual_reuses_full_input_quantization():
    q1 = quantize_weight(torch.ones(3, 8))
    q2 = quantize_weight(torch.ones(3, 2))
    module = W4A4MXPRQuantLinear(
        q1_weight=q1.value,
        q1_scale=q1.scale,
        q2_weight=q2.value,
        q2_scale=q2.scale,
        residual_indices=torch.tensor([6, 7]),
        bias=None,
    )
    inputs = torch.tensor([[10.0, 1.0, 2.0, -3.0, 4.0, 0.0, 0.01, 0.02]])
    a4 = module.input_quantizer(inputs)
    separately_quantized = module.input_quantizer(inputs[:, [6, 7]])
    assert not torch.equal(a4[:, [6, 7]], separately_quantized)
    expected = F.linear(a4, q1.dequantize()) + F.linear(a4[:, [6, 7]], q2.dequantize())
    torch.testing.assert_close(module(inputs), expected, rtol=0, atol=0)
