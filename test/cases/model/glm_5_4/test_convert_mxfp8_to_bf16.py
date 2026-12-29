# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodelslim is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import json
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file

from cases.model.glm_5_4.test_ep import _mock_ep
from cases.model.glm_5_4.test_glm_5_4_loop import tiny_config, tiny_skeleton_weights
from msmodelslim.model.glm_5.convert_fp8_to_bf16 import get_inv_tensor
from msmodelslim.model.glm_5_4 import convert_mxfp8_to_bf16, model_adapter
from msmodelslim.model.glm_5_4.convert_mxfp8_to_bf16 import (
    convert_module_mxfp8_to_bf16,
    iter_fp8_scales,
    weight_dequant,
)
from msmodelslim.model.glm_5_4.model import PreviewPlaceholder, Transformer
from msmodelslim.model.glm_5_4.model_adapter import GLM54ModelAdapter
from msmodelslim.utils.exception import InvalidModelError


@pytest.mark.parametrize("native", [False, True])
def test_mxfp8_per_row_exponents_and_partial_last_block(native):
    bits = torch.tensor([[126, 128], [129, 125]], dtype=torch.uint8)
    if native:
        if not hasattr(torch, "float8_e8m0fnu"):
            pytest.skip("Native E8M0 requires a newer torch")
        bits = bits.view(torch.float8_e8m0fnu)
    weight = torch.tensor([0.5, -1.5, 2.0, -0.25]).repeat(2, 9)[:, :35].to(torch.float8_e4m3fn)
    factors = torch.tensor([[0.5, 2.0], [4.0, 0.25]]).repeat_interleave(32, dim=1)[:, :35]
    expected = (weight.float() * factors).bfloat16()
    actual = weight_dequant(weight.bfloat16(), bits)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "scale",
    [
        torch.ones(2, 1, dtype=torch.uint8),
        torch.full((2, 2), 255, dtype=torch.uint8),
        torch.ones(2, 2, dtype=torch.float32),
    ],
)
def test_reject_malformed_scale(scale):
    proj = torch.nn.Linear(64, 2, bias=False, dtype=torch.bfloat16)
    original = proj.weight.detach().clone()
    with pytest.raises(InvalidModelError, match=r"proj\.weight"):
        convert_module_mxfp8_to_bf16("proj", proj, scale)
    torch.testing.assert_close(proj.weight, original, rtol=0, atol=0)


def _write_checkpoint(directory, weights, scales):
    weight_map = {}
    for name, tensors in (("weights.safetensors", weights), ("scales.safetensors", scales)):
        save_file(tensors, str(directory / name))
        weight_map.update(dict.fromkeys(tensors, name))
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")


def test_scale_lookup_reads_one_module_at_a_time_with_glm5(tmp_path):
    names = {"self_attn.indexer.weights_proj": "layers.1.self_attn.indexers_proj", "shared_head.head": "lm_head"}
    scales = {
        "layers.1.self_attn.indexers_proj.weight_scale_inv": torch.tensor([[128]], dtype=torch.uint8),
        "lm_head.weight_scale_inv": torch.tensor([[126]], dtype=torch.uint8),
    }
    _write_checkpoint(tmp_path, {}, scales)
    assert convert_mxfp8_to_bf16.get_inv_tensor is get_inv_tensor
    with patch.object(convert_mxfp8_to_bf16, "get_inv_tensor", wraps=get_inv_tensor) as read:
        loaded = iter_fp8_scales(str(tmp_path), names)
        read.assert_not_called()
        for count, (local_name, module_name) in enumerate(names.items(), start=1):
            local, source, scale = next(loaded)
            assert read.call_count == count
            assert read.call_args.args[0] == module_name
            assert (local, source) == (local_name, module_name)
            torch.testing.assert_close(scale, scales[module_name + ".weight_scale_inv"])


@pytest.fixture(name="adapter")
def adapter_fixture(tmp_path):
    original_dtype = torch.get_default_dtype()
    instance = GLM54ModelAdapter.__new__(GLM54ModelAdapter)
    instance.model_path = tmp_path
    instance.config = tiny_config()
    instance.config.num_nextn_predict_layers = 1
    instance.config.include_nextn_quant = True
    try:
        yield instance
    finally:
        torch.set_default_dtype(original_dtype)


def test_init_model_rejects_missing_first_layer_weight(adapter):
    weights = tiny_skeleton_weights()
    missing_key = "model.language_model.layers.0.self_attn.q_a_proj.weight"
    del weights[missing_key]
    _write_checkpoint(adapter.model_path, weights, {})
    with pytest.raises(RuntimeError) as exc_info:
        adapter.init_model()
    assert missing_key in str(exc_info.value)


def test_standard_fp8_uses_glm5_converter(adapter):
    from msmodelslim.model.glm_5.convert_fp8_to_bf16 import auto_convert_module_fp8_to_bf16

    weights = tiny_skeleton_weights()
    weights["lm_head.weight"] = torch.ones(32, 32).to(torch.float8_e4m3fn)
    scales = {"lm_head.weight_scale_inv": torch.tensor([[4.0]], dtype=torch.float32)}
    _write_checkpoint(adapter.model_path, weights, scales)
    assert model_adapter.auto_convert_module_fp8_to_bf16 is auto_convert_module_fp8_to_bf16
    with patch.object(model_adapter, "auto_convert_module_fp8_to_bf16", wraps=auto_convert_module_fp8_to_bf16) as fp8:
        model = adapter.init_model()
        fp8.assert_called_once_with("", model, str(adapter.model_path))
    assert torch.all(model.lm_head.weight == 4)


def test_weight_scale_alone_does_not_replace_missing_inv(adapter):
    weights = tiny_skeleton_weights()
    weights["lm_head.weight"] = torch.ones(32, 32).to(torch.float8_e4m3fn)
    scales = {"lm_head.weight_scale": torch.full((32, 1), 128, dtype=torch.uint8)}
    _write_checkpoint(adapter.model_path, weights, scales)
    with pytest.raises(InvalidModelError, match="lm_head.weight_scale_inv"):
        adapter.init_model()


def test_fp8_alias_uses_the_resolved_scale(adapter):
    key = "model.lm_head.weight"
    weights = tiny_skeleton_weights()
    del weights["lm_head.weight"]
    weights[key] = torch.ones(32, 32).to(torch.float8_e4m3fn)
    scales = {key + "_scale_inv": torch.tensor([[0.25]], dtype=torch.float32)}
    _write_checkpoint(adapter.model_path, weights, scales)
    with patch.object(model_adapter, "auto_convert_module_fp8_to_bf16") as fp8:
        model = adapter.init_model()
        fp8.assert_not_called()
    assert torch.all(model.lm_head.weight == 0.25)


def test_loop_gate_uses_unprefixed_checkpoint_module_name(adapter):
    weights = tiny_skeleton_weights()
    del weights["model.language_model.loop_damp_gates.0.weight"]
    weights["loop_region_gate_1_0.weight"] = torch.ones(1, 32).to(torch.float8_e4m3fn)
    scales = {"loop_region_gate_1_0.weight_scale_inv": torch.tensor([[129]], dtype=torch.uint8)}
    _write_checkpoint(adapter.model_path, weights, scales)
    gate = adapter.init_model().model.language_model.loop_damp_gates[0]
    torch.testing.assert_close(gate.weight, torch.full((1, 32), 4.0, dtype=torch.bfloat16))


def test_mixed_checkpoint_skeleton_reloaded_loop_and_mtp(adapter):
    weights = Transformer(adapter.config).bfloat16().state_dict()
    prefix = "model.language_model.layers"
    mtp = f"{prefix}.{adapter.config.num_hidden_layers}"
    scales = {}

    def set_fp8(name, scale):
        weights[name] = torch.full_like(weights[name], 1.5).to(torch.float8_e4m3fn)
        if isinstance(scale, float):
            scales[name + "_scale_inv"] = torch.tensor([[scale]], dtype=torch.float32)
        else:
            rows, cols = weights[name].shape
            scales[name + "_scale_inv"] = torch.full((rows, (cols + 31) // 32), scale, dtype=torch.uint8)

    set_fp8("lm_head.weight", 128)
    set_fp8(f"{prefix}.0.mlp.experts.0.down_proj.weight", 126)
    set_fp8(f"{prefix}.1.mlp.experts.0.up_proj.weight", 4.0)
    set_fp8(f"{prefix}.1.mlp.experts.1.up_proj.weight", 129)
    set_fp8(f"{mtp}.self_attn.indexer.wk.weight", 125)
    weights[f"{mtp}.shared_head.head.weight"].zero_()
    key = f"{prefix}.1.self_attn.indexer.weights_proj.weight"
    alias = "layers.1.self_attn.indexers_proj.weight"
    weights[alias] = weights.pop(key)
    set_fp8(alias, 130)
    _write_checkpoint(adapter.model_path, weights, scales)
    files = set(adapter.model_path.iterdir())

    model = adapter.init_model()
    layers = model.model.language_model.layers
    assert torch.all(layers[0].mlp.experts[0].down_proj.weight == 0.75)
    torch.testing.assert_close(layers[0].mlp.gate.weight, weights[f"{prefix}.0.mlp.gate.weight"], rtol=0, atol=0)
    assert torch.all(model.lm_head.weight == 3)

    with (
        patch.object(
            model_adapter, "auto_convert_module_fp8_to_bf16", wraps=model_adapter.auto_convert_module_fp8_to_bf16
        ) as fp8,
        patch.object(
            convert_mxfp8_to_bf16, "convert_module_mxfp8_to_bf16", wraps=convert_module_mxfp8_to_bf16
        ) as mxfp8,
    ):
        for _ in range(2):
            layer = adapter.load_decoder_if_not_exist(model, f"{prefix}.1", 1)
            assert layer.mlp.experts[1].up_proj.weight.dtype == torch.bfloat16
            assert torch.all(layer.mlp.experts[0].up_proj.weight == 6)
            assert torch.all(layer.mlp.experts[1].up_proj.weight == 6)
            assert torch.all(layer.self_attn.indexer.weights_proj.weight == 12)
            assert adapter.load_decoder_if_not_exist(model, f"{prefix}.1", 1) is layer
            layers[1] = PreviewPlaceholder()
        fp8.assert_not_called()
        converted = [call.args[0] for call in mxfp8.call_args_list]
        expected = [f"{prefix}.1.mlp.experts.1.up_proj", "layers.1.self_attn.indexers_proj"]
        assert sorted(converted) == sorted(expected * 2)

    with patch("msmodelslim.model.glm_5_4.model_adapter.get_logger") as logger:
        layer = adapter.load_decoder_if_not_exist(model, mtp, adapter.config.num_hidden_layers)
        logger.return_value.warning.assert_not_called()
    assert torch.all(layer.shared_head.head.weight == 3)
    assert torch.all(layer.self_attn.indexer.wk.weight == 0.375)
    assert set(adapter.model_path.iterdir()) == files


@pytest.mark.parametrize("rank", [0, 1])
def test_ep_only_needs_local_expert_scales(adapter, monkeypatch, rank):
    prefix = "model.language_model.layers.0.mlp.experts"
    weights = tiny_skeleton_weights()
    for idx in range(2):
        weights[f"{prefix}.{idx}.down_proj.weight"] = torch.ones(32, 32).to(torch.float8_e4m3fn)
    scales = {f"{prefix}.{rank}.down_proj.weight_scale_inv": torch.full((32, 1), 128, dtype=torch.uint8)}
    _write_checkpoint(adapter.model_path, weights, scales)
    _mock_ep(monkeypatch, rank)
    experts = adapter.init_model().model.language_model.layers[0].mlp.experts
    assert experts[1 - rank] is None
    assert torch.all(experts[rank].down_proj.weight == 2)


def test_vision_fallback_keeps_only_dequantized_weight(adapter):
    key = "model.visual.proj.weight"
    weights = tiny_skeleton_weights()
    weights[key] = torch.ones(2, 32).to(torch.float8_e4m3fn)
    scales = {key + "_scale_inv": torch.full((2, 1), 126, dtype=torch.uint8)}
    _write_checkpoint(adapter.model_path, weights, scales)
    visual = adapter.init_model().model.visual
    assert list(visual.state_dict()) == ["proj.weight"]
    torch.testing.assert_close(visual.proj.weight, torch.full((2, 32), 0.5, dtype=torch.bfloat16))


def test_vision_fallback_resolves_nested_projections_and_preserves_bf16(adapter):
    weights = {
        **tiny_skeleton_weights(),
        "model.visual.block.up.weight": torch.ones(2, 32).to(torch.float8_e4m3fn),
        "model.visual.block.down.weight": torch.ones(2, 32).to(torch.float8_e4m3fn),
        "model.visual.norm.weight": torch.tensor([1.5, -2.0], dtype=torch.bfloat16),
    }
    scales = {
        "model.visual.block.up.weight_scale_inv": torch.full((2, 1), 128, dtype=torch.uint8),
        "model.visual.block.down.weight_scale_inv": torch.tensor([[0.25]], dtype=torch.float32),
    }
    _write_checkpoint(adapter.model_path, weights, scales)
    visual = adapter.init_model().model.visual
    assert set(visual.state_dict()) == {"block.up.weight", "block.down.weight", "norm.weight"}
    torch.testing.assert_close(visual.block.up.weight, torch.full((2, 32), 2.0, dtype=torch.bfloat16))
    torch.testing.assert_close(visual.block.down.weight, torch.full((2, 32), 0.25, dtype=torch.bfloat16))
    torch.testing.assert_close(visual.norm.weight, weights["model.visual.norm.weight"])


def test_vision_fallback_reports_missing_scale_by_full_name(adapter):
    weights = tiny_skeleton_weights()
    weights["model.visual.block.proj.weight"] = torch.ones(2, 32).to(torch.float8_e4m3fn)
    _write_checkpoint(adapter.model_path, weights, {})
    with pytest.raises(InvalidModelError, match=r"model\.visual\.block\.proj\.weight_scale_inv"):
        adapter.init_model()
