# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodelslim is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import pytest
import torch

from cases.model.glm_5_4.test_glm_5_4_loop import tiny_config
from msmodelslim.model.glm_5_4.model import Transformer
from msmodelslim.model.glm_5_4.model_adapter import GLM54ModelAdapter
from msmodelslim.model.glm_5_4.quarot import get_ln_fuse_map, get_rotate_map
from msmodelslim.utils.exception import SchemaValidateError


def _mock_ep(monkeypatch, rank):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)


@pytest.mark.parametrize("rank", [0, 1])
def test_ep_maps_only_local_experts_including_mtp(monkeypatch, rank):
    adapter = GLM54ModelAdapter.__new__(GLM54ModelAdapter)
    adapter.config = tiny_config()
    _mock_ep(monkeypatch, rank)
    adapter.config.include_nextn_quant = True
    adapter.config.num_nextn_predict_layers = 1
    shard = Transformer(adapter.config)
    mappings = {entry.mapping.source for entry in adapter.get_adapter_config_for_subgraph()}
    assert len(shard.model.language_model.layers) == adapter.config.num_hidden_layers + 1
    fused = get_ln_fuse_map(adapter.config)
    _, pairs, _ = get_rotate_map(adapter.config, block_size=-1)
    for idx, layer in enumerate(shard.model.language_model.layers):
        prefix = f"model.language_model.layers.{idx}"
        assert layer.mlp.experts[rank] is not None and layer.mlp.experts[1 - rank] is None
        for expert in range(2):
            name = f"{prefix}.mlp.experts.{expert}"
            assert (f"{name}.up_proj" in mappings) == (expert == rank)
            assert (f"{name}.gate_proj" in fused[f"{prefix}.post_attention_layernorm"]) == (expert == rank)
            assert (f"{name}.down_proj" in pairs["rot"].left_rot) == (expert == rank)


def test_ep_gathers_uneven_tokens_and_returns_only_local_outputs(monkeypatch):
    config = tiny_config()
    config.num_experts_per_tok = 2
    reference = Transformer(config).eval().model.language_model.layers[1].mlp
    inputs = [torch.randn(1, n, 32) for n in (5, 3)]
    expected = [reference(x) for x in inputs]
    _mock_ep(monkeypatch, 1)
    shard = Transformer(config).eval().model.language_model.layers[1].mlp
    shard.load_state_dict(reference.state_dict(), strict=False)
    flat = torch.cat(inputs, dim=1).squeeze(0)
    weights, indices = reference.gate(flat)
    remote = reference.experts[0](flat) * (weights * (indices == 0)).sum(-1, keepdim=True)

    def gather(outputs, local):
        if local.ndim == 1:
            outputs[0].fill_(5)
        else:
            assert local.shape == (5, 32)
            outputs[0].copy_(inputs[0][0])
        outputs[1].copy_(local)

    monkeypatch.setattr(torch.distributed, "all_gather", gather)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda mixed: mixed.add_(remote))
    torch.testing.assert_close(shard(inputs[1]), expected[1])


def test_ep_requires_even_shards(monkeypatch):
    config = tiny_config()
    _mock_ep(monkeypatch, 0)
    config.n_routed_experts = 3
    with pytest.raises(SchemaValidateError, match="divisible"):
        Transformer(config)
