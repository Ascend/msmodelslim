# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodelslim is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.quantization_algorithm.prquant import PRQuantProcessor, PRQuantProcessorConfig
from msmodelslim.utils.exception import SchemaValidateError, UnsupportedError


def make_block(packed_experts=False, intermediate_size=8):
    block = nn.Module()
    block.config = SimpleNamespace(
        model_type="qwen3_moe", num_experts=2, num_hidden_layers=1, moe_intermediate_size=intermediate_size
    )
    if packed_experts:
        block.experts = nn.Module()
        block.experts.gate_up_proj = nn.Parameter(torch.randn(2, 2 * intermediate_size, 8))
        block.experts.down_proj = nn.Parameter(torch.randn(2, 8, intermediate_size))
    else:
        block.experts = nn.ModuleList([nn.Module(), nn.Module()])
        for expert in block.experts:
            expert.gate_proj = nn.Linear(8, intermediate_size, bias=False)
            expert.up_proj = nn.Linear(8, intermediate_size, bias=False)
            expert.down_proj = nn.Linear(intermediate_size, 8, bias=False)
    return block


@pytest.fixture(name="make_processor")
def _make_processor(qwen3_moe_adapter, decoder_model):
    def make(block, include, exclude):
        layer = nn.Module()
        layer.mlp = block
        return PRQuantProcessor(
            decoder_model(layer),
            PRQuantProcessorConfig(include=include, exclude=exclude),
            adapter=qwen3_moe_adapter(block.config),
        )

    return make


def test_prquant_subgraphs_follow_dense_and_sparse_layers(qwen3_moe_adapter):
    adapter = qwen3_moe_adapter(
        SimpleNamespace(
            num_hidden_layers=4,
            num_experts=2,
            decoder_sparse_step=2,
            mlp_only_layers=[1],
        )
    )
    subgraphs = adapter.get_prquant_subgraph_configs()
    expected = [
        "model.layers.0.mlp",
        "model.layers.1.mlp",
        "model.layers.2.mlp",
        "model.layers.3.mlp.experts.0",
        "model.layers.3.mlp.experts.1",
    ]
    assert [cfg.mapping.targets for cfg in subgraphs] == [[f"{path}.down_proj"] for path in expected]
    assert [cfg.mapping.source for cfg in subgraphs] == [f"{path}.up_proj" for path in expected]
    assert [cfg.extra_config["gate_proj_name"] for cfg in subgraphs] == [f"{path}.gate_proj" for path in expected]


def test_prquant_reuses_the_model_adapter_expert_mapping(qwen3_moe_adapter, monkeypatch):
    adapter = qwen3_moe_adapter(SimpleNamespace(num_hidden_layers=1, num_experts=2))
    common = [cfg for cfg in adapter.get_adapter_config_for_subgraph() if cfg.subgraph_type == "up-down"]
    expert = common[1]
    expert.mapping.source = "model.layers.0.mlp.experts.1.expand"
    expert.extra_config = {"group_method": "max"}
    monkeypatch.setattr(adapter, "get_adapter_config_for_subgraph", lambda: [expert])

    (subgraph,) = adapter.get_prquant_subgraph_configs()

    assert subgraph.mapping == expert.mapping
    assert subgraph.extra_config == {
        "group_method": "max",
        "gate_proj_name": "model.layers.0.mlp.experts.1.gate_proj",
    }
    assert expert.extra_config == {"group_method": "max"}


@pytest.mark.parametrize(
    "exclude,top_n,width,error",
    [
        (["*.experts.1.down_proj"], 32, 32, "moe_intermediate_size"),
        ([], 0, 32, "top_n to be a positive multiple of 32"),
        ([], 17, 32, "top_n to be a positive multiple of 32"),
        ([], 32, 48, "positive input width aligned to 32"),
    ],
)
def test_expanded_export_rejects_partial_or_unaligned_moe_groups(
    exclude, top_n, width, error, qwen3_moe_adapter, decoder_model
):
    layer = nn.Module()
    layer.mlp = make_block(intermediate_size=width)
    experts = layer.mlp.experts
    processor = PRQuantProcessor(
        decoder_model(layer),
        PRQuantProcessorConfig(include=["*.experts.*.down_proj"], exclude=exclude, top_n=top_n, export_mode="expanded"),
        adapter=qwen3_moe_adapter(layer.mlp.config),
    )

    with pytest.raises(SchemaValidateError, match=error):
        processor.pre_run()

    assert layer.mlp.experts is experts


def test_expanded_export_rejects_missing_expert_mapping(qwen3_moe_adapter, decoder_model, monkeypatch):
    layer = nn.Module()
    layer.mlp = make_block(intermediate_size=32)
    experts = layer.mlp.experts
    adapter = qwen3_moe_adapter(layer.mlp.config)
    missing_down = "model.layers.0.mlp.experts.1.down_proj"
    mappings = [
        config for config in adapter.get_adapter_config_for_subgraph() if missing_down not in config.mapping.targets
    ]
    monkeypatch.setattr(adapter, "get_adapter_config_for_subgraph", lambda: mappings)
    processor = PRQuantProcessor(
        decoder_model(layer),
        PRQuantProcessorConfig(include=["*.experts.*.down_proj"], top_n=32, export_mode="expanded"),
        adapter=adapter,
    )

    with pytest.raises(SchemaValidateError, match=r"missing up-down mapping.*experts\.1\.down_proj"):
        processor.pre_run()

    assert layer.mlp.experts is experts


class TestPRQuantMoESelection:
    """Cover shared ConfigSet semantics and selected MoE projection validation."""

    @pytest.mark.parametrize(
        "include,exclude,expected",
        [
            (["model.layers.{0,1}.mlp.experts.?.down_proj"], ["*.experts.1.*"], [0]),
            ([], [], []),
        ],
    )
    def test_preprocess_matches_standard_configset_when_patterns_select_experts(
        self, include, exclude, expected, make_processor
    ):
        """场景：通配、花括号及排除配置。预期：与公共 ConfigSet 语义一致。"""
        block = make_block()
        processor = make_processor(block, include, exclude)
        processor.preprocess(BatchProcessRequest(name="model.layers.0.mlp", module=block, datas=[]))
        assert [subgraph.down_proj_name for subgraph in processor._subgraphs] == [
            f"model.layers.0.mlp.experts.{index}.down_proj" for index in expected
        ]

    def test_preprocess_keeps_calibration_forward_when_block_is_excluded(self, monkeypatch, make_processor):
        block = make_block(packed_experts=True)
        original = block.experts
        monkeypatch.setattr(block, "forward", lambda inputs: inputs + 1)
        processor = make_processor(block, ["*"], ["model.layers.0.*"])
        inputs = torch.randn(2, 8)
        request = BatchProcessRequest(name="model.layers.0.mlp", module=block, datas=[((inputs,), {})])
        processor.preprocess(request)
        assert not processor._subgraphs
        assert block.experts is original
        assert request.outputs is not None
        torch.testing.assert_close(request.outputs[0], inputs + 1)

    def test_preprocess_reports_supported_transformers_version_for_selected_packed_experts(self, make_processor):
        block = make_block(packed_experts=True)
        original = block.experts
        processor = make_processor(block, ["*"], [])
        with pytest.raises(UnsupportedError, match=r"4\.57\.6") as error:
            processor.preprocess(BatchProcessRequest(name="model.layers.0.mlp", module=block, datas=[]))
        assert "model.layers.0.mlp" in str(error.value)
        assert block.experts is original

    def test_preprocess_raises_when_one_selected_expert_is_incompatible(self, make_processor):
        """场景：一个专家正常，另一个选中专家缺少投影。预期：不能部分成功。"""
        block = make_block()
        del block.experts[1].gate_proj
        processor = make_processor(block, ["*"], [])
        with pytest.raises(SchemaValidateError, match=r"model.layers.0.mlp.experts.1"):
            processor.preprocess(BatchProcessRequest(name="model.layers.0.mlp", module=block, datas=[]))

    def test_post_run_raises_when_every_expert_is_excluded(self, make_processor):
        """场景：整次运行未转换任何专家。预期：结束时明确报错。"""
        block = make_block()
        processor = make_processor(block, ["*"], ["*"])
        processor.pre_run()
        processor.preprocess(BatchProcessRequest(name="model.layers.0.mlp", module=block, datas=[]))
        with pytest.raises(SchemaValidateError, match="did not transform any projection groups"):
            processor.post_run()
