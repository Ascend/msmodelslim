# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodelslim is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest, DataUnit
from msmodelslim.core.quantization_algorithm.anti_outlier.flex_smooth.processor import (
    FlexSmoothQuantProcessor,
    FlexSmoothQuantProcessorConfig,
)
from msmodelslim.core.quantization_schema import AutoFakeQuantLinear
from msmodelslim.core.quantization_schema.prquant import W4A4MXPRQuantLinear
from msmodelslim.core.quantization_schema.prquant import PRQUANT_ACT_SCHEME
from msmodelslim.core.quantization_algorithm.prquant import PRQuantProcessor, PRQuantProcessorConfig
from msmodelslim.core.quantization_algorithm.prquant import quant as prquant_quant
from msmodelslim.core.quantization_algorithm.prquant.quant import (
    QuantizedWeight,
    build_tail_permutation,
    quantize_weight,
)
from msmodelslim.core.runner.generated_runner import GeneratedProcessUnit, GeneratedRunner
from msmodelslim.model.interface_hub import PRQuantInterface
from msmodelslim.utils.exception import SchemaValidateError, UnsupportedError


class _TinyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(8, 32, bias=False)
        self.up_proj = nn.Linear(8, 32, bias=False)
        self.down_proj = nn.Linear(32, 8, bias=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(value)) * self.up_proj(value))


class _TinyDecoderLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mlp = _TinyMLP()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.mlp(value)


def test_quantize_weight_decodes_mxfp4_shared_exponent():
    # With exponent -2, the normalized values are 7.5, 1.25 and 0.5.
    weight = quantize_weight(torch.tensor([[1.875, 0.3125, 0.125]]))
    torch.testing.assert_close(weight.scale, torch.tensor([[-2.0]]))
    torch.testing.assert_close(weight.dequantize(), torch.tensor([[1.5, 0.25, 0.125]]))


def test_chunked_residual_selection_matches_full_fp32_column_scores(monkeypatch):
    weight = torch.tensor(
        [
            [-12, 5, 18, -8, 3.5, 6, -7],
            [12, -5, 0, 8, 3.5, -6, 7],
            [-12, 5, 0, -8, 3.5, 6, -7],
            [12, -5, 0, 8, 3.5, -6, 7],
        ],
        dtype=torch.bfloat16,
    )
    monkeypatch.setattr(prquant_quant, "_COLUMN_SCORE_CHUNK_ELEMENTS", 12)
    top_n = 4
    fp32_weight = weight.float()
    selected = fp32_weight.abs().mean(dim=0).topk(top_n).indices
    expected_permutation = torch.tensor([1, 2, 4, *selected.tolist()])
    expected_weight = fp32_weight.index_select(1, expected_permutation)
    expected_q1 = quantize_weight(expected_weight)
    expected_residual = expected_weight[:, -top_n:] - expected_q1.dequantize()[:, -top_n:]
    expected_q2 = quantize_weight(expected_residual)

    permutation, q1, q2 = prquant_quant.quantize_residual_branches(weight, top_n)

    torch.testing.assert_close(permutation, expected_permutation)
    torch.testing.assert_close(q1.value, expected_q1.value, rtol=0, atol=0)
    torch.testing.assert_close(q1.scale, expected_q1.scale, rtol=0, atol=0)
    torch.testing.assert_close(q2.value, expected_q2.value, rtol=0, atol=0)
    torch.testing.assert_close(q2.scale, expected_q2.scale, rtol=0, atol=0)


def test_dense_prquant_adds_gate_path_to_its_own_subgraph_config(qwen3_dense_adapter):
    assert isinstance(qwen3_dense_adapter, PRQuantInterface)
    common = next(
        cfg for cfg in qwen3_dense_adapter.get_adapter_config_for_subgraph() if cfg.subgraph_type == "up-down"
    )
    [specialized] = qwen3_dense_adapter.get_prquant_subgraph_configs()

    assert specialized.mapping == common.mapping
    assert specialized.extra_config == {"gate_proj_name": "model.layers.0.mlp.gate_proj"}
    assert common.extra_config is None


def test_prquant_permutation_preserves_mlp_when_quant_is_identity(monkeypatch, qwen3_dense_adapter, decoder_model):
    torch.manual_seed(7)
    block = _TinyDecoderLayer().eval()
    inputs = torch.randn(2, 5, 8)
    expected = block(inputs).detach()
    config = PRQuantProcessorConfig(top_n=8)
    processor = PRQuantProcessor(decoder_model(block), config, adapter=qwen3_dense_adapter)
    request = BatchProcessRequest(
        name="model.layers.0",
        module=block,
        datas=[],
    )

    def identity_quant(weight):
        rows, columns = weight.shape
        block_size = PRQUANT_ACT_SCHEME.dtype.mx_finfo.block_size
        groups = (columns + block_size - 1) // block_size
        return QuantizedWeight(
            weight.detach().clone(),
            torch.zeros((rows, groups), device=weight.device),
        )

    monkeypatch.setattr("msmodelslim.core.quantization_algorithm.prquant.quant.quantize_weight", identity_quant)
    monkeypatch.setattr("msmodelslim.core.quantization_algorithm.prquant.processor.quantize_weight", identity_quant)
    monkeypatch.setattr(
        "msmodelslim.core.quantization_schema.activation.per_block.fake_quantize", lambda storage, _: storage
    )
    monkeypatch.setattr(
        "msmodelslim.core.quantization_schema.w4a4_mx_dynamic.fake_quantize", lambda storage, _: storage
    )

    processor.preprocess(request)
    processor.process(request)
    actual = block(inputs)

    assert processor._processed == 1
    assert isinstance(block.mlp.down_proj, W4A4MXPRQuantLinear)
    assert isinstance(block.mlp.down_proj, AutoFakeQuantLinear)
    assert torch.allclose(actual, expected, atol=2e-5, rtol=2e-5)


def test_prquant_quantizes_weights_with_visit_only_runner(qwen3_dense_adapter, decoder_model):
    block = _TinyDecoderLayer().eval()
    model = decoder_model(block)
    model.tie_weights = lambda: None
    config = PRQuantProcessorConfig(top_n=4)
    processor = PRQuantProcessor(model, config, adapter=qwen3_dense_adapter)
    recorded = DataUnit(None, None)
    unit = GeneratedProcessUnit(model, processor, recorded)

    GeneratedRunner(qwen3_dense_adapter).generated_schedule([unit], model, calib_data=None)

    assert recorded.output is None
    assert processor._processed == 1
    assert isinstance(block.mlp.down_proj, W4A4MXPRQuantLinear)
    assert block.mlp.down_proj.q1_weight.dtype != torch.bfloat16
    assert torch.isfinite(block.mlp.down_proj.q1_weight).all()
    assert block.mlp.down_proj.q2_weight.shape == (8, 4)


def test_processor_uses_adapter_paths_for_nonstandard_projection_names(up_down_adapter):
    model = nn.Module()
    model.activation = nn.Linear(8, 32, bias=False)
    model.expand = nn.Linear(8, 32, bias=False)
    model.reduce = nn.Linear(32, 8, bias=False)
    adapter = up_down_adapter("activation", "expand", "reduce")
    config = PRQuantProcessorConfig(include=["reduce"])
    processor = PRQuantProcessor(model, config, adapter=adapter)
    request = BatchProcessRequest(name="", module=model, datas=[])

    processor.preprocess(request)
    processor.process(request)

    assert processor._processed == 1
    assert isinstance(model.activation, AutoFakeQuantLinear)
    assert isinstance(model.expand, AutoFakeQuantLinear)
    assert isinstance(model.reduce, W4A4MXPRQuantLinear)


def test_processor_requires_prquant_interface():
    adapter = SimpleNamespace(get_adapter_config_for_subgraph=lambda: [])
    with pytest.raises(UnsupportedError, match="PRQuantInterface") as error:
        PRQuantProcessor(nn.Module(), PRQuantProcessorConfig(), adapter=adapter)

    assert "get_prquant_subgraph_configs" in error.value.action


def test_expanded_export_requires_adapter_expansion_groups(up_down_adapter):
    adapter = up_down_adapter("gate", "up", "down")
    processor = PRQuantProcessor(nn.Module(), PRQuantProcessorConfig(export_mode="expanded"), adapter=adapter)

    with pytest.raises(SchemaValidateError, match="expansion groups") as error:
        processor.pre_run()

    assert "dual_branch" in error.value.action


def test_prquant_quantizes_weights_after_external_fused_flexsmooth(qwen3_dense_adapter, decoder_model):
    torch.manual_seed(21)
    dtype = torch.bfloat16
    block = _TinyDecoderLayer().to(dtype).eval()
    model = decoder_model(block)
    inputs = torch.randn(2, 5, 8, dtype=dtype)
    config = PRQuantProcessorConfig(top_n=4)
    processor = PRQuantProcessor(model, config, adapter=qwen3_dense_adapter)
    request = BatchProcessRequest(name="model.layers.0", module=block, datas=[((inputs,), {})])

    original = block.mlp.down_proj.weight.detach().clone()
    smooth = FlexSmoothQuantProcessor(
        model,
        FlexSmoothQuantProcessorConfig(
            enable_subgraph_type=["up-down"],
            include=["model.layers.0.mlp.up_proj"],
            alpha=0.6,
            beta=0.1,
        ),
        qwen3_dense_adapter,
    )
    GeneratedProcessUnit(model, smooth, DataUnit(None, None)).run_step(request)
    smoothed = block.mlp.down_proj.weight.detach().float()
    assert not torch.equal(smoothed, original.float())

    selected = smoothed.abs().mean(dim=0).topk(config.top_n).indices
    permuted = smoothed.index_select(1, build_tail_permutation(selected, smoothed.shape[1]))
    q1 = quantize_weight(permuted)
    tail = permuted[:, -config.top_n :] - q1.dequantize()[:, -config.top_n :]
    q2 = quantize_weight(tail)
    GeneratedProcessUnit(model, processor, DataUnit(None, None)).run_step(request)

    down_proj = block.mlp.down_proj
    torch.testing.assert_close(down_proj.q1_weight, q1.value, rtol=0, atol=0)
    torch.testing.assert_close(down_proj.q1_scale, q1.scale)
    torch.testing.assert_close(down_proj.q2_weight, q2.value, rtol=0, atol=0)
    torch.testing.assert_close(down_proj.q2_scale, q2.scale)
    torch.testing.assert_close(down_proj.residual_indices, torch.arange(28, 32))


def test_non_fused_prquant_scales_and_permutes_before_activation_quantization(non_fusion_adapter):
    model = nn.Sequential(nn.Linear(4, 1, bias=False))
    weight = torch.tensor([[16.0, 1.0, 1.0, 1.0]])
    with torch.no_grad():
        model[0].weight.copy_(weight)
    inputs = torch.tensor([[4.0, 1.0, 9.0, 16.0], [-2.0, 4.0, -4.0, 1.0]])
    config = PRQuantProcessorConfig(top_n=1)
    adapter = non_fusion_adapter("0")
    processor = PRQuantProcessor(model, config, adapter=adapter)
    request = BatchProcessRequest(name="", module=model, datas=[((inputs,), {})])
    smooth_config = FlexSmoothQuantProcessorConfig(alpha=0.5, beta=0.125, enable_subgraph_type=["up-down"])
    smooth = FlexSmoothQuantProcessor(model, smooth_config, adapter)

    GeneratedProcessUnit(model, smooth, DataUnit(None, None)).run_step(request)
    GeneratedProcessUnit(model, processor, DataUnit(None, None)).run_step(request)
    quantizer_inputs = []
    handle = model[0].input_quantizer.register_forward_pre_hook(lambda _, args: quantizer_inputs.append(args[0]))
    try:
        assert torch.isfinite(model(inputs)).all()
    finally:
        handle.remove()

    scale = inputs.abs().amax(dim=0).pow(smooth_config.alpha) / weight[0].pow(smooth_config.beta)
    permutation = torch.tensor([1, 2, 3, 0])
    assert len(quantizer_inputs) == 1
    torch.testing.assert_close(quantizer_inputs[0], (inputs / scale).index_select(-1, permutation))
    torch.testing.assert_close(model[0].residual_indices, torch.tensor([3]))
