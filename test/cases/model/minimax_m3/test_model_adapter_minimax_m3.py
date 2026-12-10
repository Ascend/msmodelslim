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
# pylint: disable=no-name-in-module,too-many-lines

import json
import os
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn


# Mock transformers.models.minimax_m3_vl before importing model_adapter
# (UT 环境 transformers 版本较低，不包含该子模块)
class _MockMiniMaxM3VLDecoderLayer:
    def __init__(self, *args, **kwargs):
        pass


class _MockMiniMaxM3VLDenseMLP:
    def __init__(self, *args, **kwargs):
        pass


# 类名必须与 transformers 原始类名一致，否则 type(module).__name__ 断言会失败
class MiniMaxM3VLRMSNorm(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))


class _MockMiniMaxM3VLSparseMoeBlock:
    def __init__(self, *args, **kwargs):
        pass


class _MockMiniMaxM3VLVisionConfig:
    def __init__(self, *args, **kwargs):
        pass


class _MockMiniMaxM3VLTextConfig:
    def __init__(self, *args, **kwargs):
        pass


_mock_vl = MagicMock()
_mock_vl.modeling_minimax_m3_vl.MiniMaxM3VLDecoderLayer = _MockMiniMaxM3VLDecoderLayer
_mock_vl.modeling_minimax_m3_vl.MiniMaxM3VLDenseMLP = _MockMiniMaxM3VLDenseMLP
_mock_vl.modeling_minimax_m3_vl.MiniMaxM3VLRMSNorm = MiniMaxM3VLRMSNorm
_mock_vl.modeling_minimax_m3_vl.MiniMaxM3VLSparseMoeBlock = _MockMiniMaxM3VLSparseMoeBlock
_mock_vl.modeling_minimax_m3_vl.apply_rotary_pos_emb = lambda query, key, cos, sin: (
    query,
    key,
)
_mock_vl.modeling_minimax_m3_vl.ALL_ATTENTION_FUNCTIONS = MagicMock()
_mock_vl.configuration_minimax_m3_vl.MiniMaxM3VLVisionConfig = _MockMiniMaxM3VLVisionConfig
_mock_vl.configuration_minimax_m3_vl.MiniMaxM3VLTextConfig = _MockMiniMaxM3VLTextConfig
sys.modules["transformers.models.minimax_m3_vl"] = _mock_vl
sys.modules["transformers.models.minimax_m3_vl.modeling_minimax_m3_vl"] = _mock_vl.modeling_minimax_m3_vl
sys.modules["transformers.models.minimax_m3_vl.configuration_minimax_m3_vl"] = _mock_vl.configuration_minimax_m3_vl

from msmodelslim.core import quantization_schema as qir  # noqa: E402
from msmodelslim.core.base.protocol import ProcessRequest  # noqa: E402
from msmodelslim.core.quantization_schema.qal import QParam  # noqa: E402
from msmodelslim.model.interface_hub import AttentionAnalysisInterface  # noqa: E402
from msmodelslim.model.minimax_m3 import model_adapter as target  # noqa: E402
from msmodelslim.model.minimax_m3 import moe_utils as ep_moe_utils  # noqa: E402
from msmodelslim.model.minimax_m3.model_adapter import (  # noqa: E402
    MiniMaxM3ModelAdapter,
    _StandardRMSNorm,
)
from msmodelslim.model.minimax_m3.moe_utils import UnstackedM3MoeBlock  # noqa: E402
from msmodelslim.core.quantization_algorithm.quant.fa3.interface import (  # noqa: E402
    FA3QuantAdapterInterface,
    FA3QuantPlaceHolder,
)
from msmodelslim.utils.exception import (  # noqa: E402
    InvalidModelError,
    SchemaValidateError,
    UnsupportedError,
)


def _make_dynamic_per_token_quantizer():
    return qir.FakeQuantActivationPerToken(QParam(scheme=qir.int8_per_token_sym))


def _adapter(**kwargs):
    adapter = MiniMaxM3ModelAdapter.__new__(MiniMaxM3ModelAdapter)
    for key, value in kwargs.items():
        setattr(adapter, key, value)
    return adapter


def _make_text_config(**kwargs):
    defaults = dict(
        hidden_size=6144,
        intermediate_size=3072,
        num_hidden_layers=2,
        num_attention_heads=64,
        num_key_value_heads=4,
        head_dim=128,
        num_local_experts=4,
    )
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


def _make_vision_config(**kwargs):
    defaults = dict(
        hidden_size=1280,
        spatial_merge_size=2,
    )
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


def _make_config(**kwargs):
    text_config = _make_text_config()
    vision_config = _make_vision_config()
    defaults = dict(
        text_config=text_config,
        vision_config=vision_config,
        model_type="minimax_m3_vl",
        image_token_index=200025,
        video_token_index=200026,
        projector_hidden_size=6144,
    )
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


# ---------------------------------------------------------------------------
# Tests: _StandardRMSNorm
# ---------------------------------------------------------------------------


def test_standard_rms_norm_forward():
    norm = _StandardRMSNorm(dim=4, eps=1e-6)
    x = torch.arange(8, dtype=torch.float32).view(2, 4)
    out = norm(x)
    assert out.shape == x.shape
    assert out.dtype == x.dtype


# ---------------------------------------------------------------------------
# Tests: __init__ and basic getters
# ---------------------------------------------------------------------------


def test_should_return_expected_values_when_basic_getters_called_given_adapter_fields():
    adapter = _adapter(
        model_type="minimax_m3_vl",
        config=_make_config(),
    )

    assert adapter.get_model_pedigree() == "minimax_m3"
    assert adapter.get_model_type() == "minimax_m3_vl"
    assert adapter.get_layer_wise_offload_device() == "meta"


def test_should_disable_hf_quantization_config_for_compressed_input():
    text_config = SimpleNamespace(quantization_config={"quant_method": "mxfp8"})
    vision_config = SimpleNamespace()
    config = SimpleNamespace(
        quantization_config={"quant_method": "mxfp8"},
        text_config=text_config,
        vision_config=vision_config,
    )

    result = MiniMaxM3ModelAdapter._disable_hf_quantization_config(config)

    assert result is config
    assert not hasattr(config, "quantization_config")
    assert not hasattr(text_config, "quantization_config")
    assert not hasattr(vision_config, "quantization_config")


# ---------------------------------------------------------------------------
# Tests: _is_moe_layer
# ---------------------------------------------------------------------------


def test_should_detect_moe_layer_when_mlp_layer_types_given_sparse():
    text_config = _make_text_config(mlp_layer_types=["sparse", "dense"])
    adapter = _adapter(config=_make_config(text_config=text_config))

    assert adapter._is_moe_layer(0) is True
    assert adapter._is_moe_layer(1) is False


def test_should_detect_moe_layer_when_mlp_layer_types_given_all_sparse():
    text_config = _make_text_config(mlp_layer_types=["sparse", "sparse"])
    adapter = _adapter(config=_make_config(text_config=text_config))

    assert adapter._is_moe_layer(0) is True
    assert adapter._is_moe_layer(1) is True


def test_should_detect_moe_layer_when_moe_layer_freq_given():
    text_config = _make_text_config(mlp_layer_types=None, moe_layer_freq=[True, False])
    adapter = _adapter(config=_make_config(text_config=text_config))

    assert adapter._is_moe_layer(0) is True
    assert adapter._is_moe_layer(1) is False


def test_should_detect_moe_layer_when_neither_mlp_types_nor_moe_freq_given():
    text_config = _make_text_config(
        mlp_layer_types=None,
        moe_layer_freq=None,
        first_k_dense_replace=2,
    )
    adapter = _adapter(config=_make_config(text_config=text_config))

    assert adapter._is_moe_layer(0) is False
    assert adapter._is_moe_layer(1) is False
    assert adapter._is_moe_layer(2) is True


# ---------------------------------------------------------------------------
# Tests: _get_num_experts
# ---------------------------------------------------------------------------


def test_should_return_num_local_experts_when_get_num_experts_called():
    text_config = _make_text_config(num_local_experts=128)
    adapter = _adapter(config=_make_config(text_config=text_config))
    assert adapter._get_num_experts() == 128


def test_should_fallback_to_n_routed_experts_when_num_local_experts_missing():
    text_config = SimpleNamespace(
        hidden_size=6144,
        intermediate_size=3072,
        num_hidden_layers=2,
        n_routed_experts=64,
    )
    adapter = _adapter(config=_make_config(text_config=text_config))
    assert adapter._get_num_experts() == 64


def test_should_return_default_experts_when_no_expert_attr_given():
    text_config = SimpleNamespace(
        hidden_size=6144,
        intermediate_size=3072,
        num_hidden_layers=2,
    )
    adapter = _adapter(config=_make_config(text_config=text_config))
    assert adapter._get_num_experts() == 128


# ---------------------------------------------------------------------------
# Tests: _is_sparse_layer
# ---------------------------------------------------------------------------


def test_should_return_false_when_sparse_freq_not_in_config(monkeypatch):
    monkeypatch.setattr(target, "json_safe_load", lambda _path: {"text_config": {}})
    adapter = _adapter(config=_make_config(), model_path="/tmp/model")
    assert adapter._is_sparse_layer(0) is False


def test_should_return_true_when_sparse_freq_has_true(monkeypatch):
    monkeypatch.setattr(
        target,
        "json_safe_load",
        lambda _path: {"text_config": {"sparse_attention_config": {"sparse_attention_freq": [True, False]}}},
    )
    adapter = _adapter(config=_make_config(), model_path="/tmp/model")
    assert adapter._is_sparse_layer(0) is True
    assert adapter._is_sparse_layer(1) is False


def test_should_return_false_on_exception(monkeypatch):
    monkeypatch.setattr(
        target,
        "json_safe_load",
        lambda _path: (_ for _ in ()).throw(Exception("file not found")),
    )
    adapter = _adapter(config=_make_config(), model_path="/tmp/model")
    assert adapter._is_sparse_layer(0) is False


# ---------------------------------------------------------------------------
# Tests: get_adapter_config_for_subgraph (all dense layers)
# ---------------------------------------------------------------------------


def test_should_build_adapter_config_when_all_dense_layers():
    text_config = _make_text_config(
        num_hidden_layers=1,
        mlp_layer_types=["dense"],
        num_local_experts=4,
    )
    adapter = _adapter(config=_make_config(text_config=text_config), model_path="/tmp/model")

    out = adapter.get_adapter_config_for_subgraph()

    norm_linear = [c for c in out if c.subgraph_type == "norm-linear"]
    ov = [c for c in out if c.subgraph_type == "ov"]
    up_down = [c for c in out if c.subgraph_type == "up-down"]

    assert len(norm_linear) == 2  # attn + mlp
    assert len(ov) == 1
    assert len(up_down) == 1

    # attn norm-linear
    assert norm_linear[0].mapping.source == "model.language_model.layers.0.input_layernorm"
    assert norm_linear[0].mapping.targets == [
        "model.language_model.layers.0.self_attn.q_proj",
        "model.language_model.layers.0.self_attn.k_proj",
        "model.language_model.layers.0.self_attn.v_proj",
    ]

    # mlp norm-linear (dense)
    assert norm_linear[1].mapping.source == "model.language_model.layers.0.post_attention_layernorm"
    assert norm_linear[1].mapping.targets == [
        "model.language_model.layers.0.mlp.gate_proj",
        "model.language_model.layers.0.mlp.up_proj",
    ]

    assert ov[0].mapping.source == "model.language_model.layers.0.self_attn.v_proj"
    assert ov[0].mapping.targets == ["model.language_model.layers.0.self_attn.o_proj"]

    assert up_down[0].mapping.source == "model.language_model.layers.0.mlp.up_proj"
    assert up_down[0].mapping.targets == ["model.language_model.layers.0.mlp.down_proj"]


def test_should_build_adapter_config_when_moe_layers():
    text_config = _make_text_config(
        num_hidden_layers=1,
        mlp_layer_types=["sparse"],
        num_local_experts=2,
    )
    adapter = _adapter(config=_make_config(text_config=text_config), model_path="/tmp/model")

    out = adapter.get_adapter_config_for_subgraph()

    norm_linear = [c for c in out if c.subgraph_type == "norm-linear"]
    assert len(norm_linear) == 2

    # MoE norm-linear targets include experts + shared_experts + gate
    assert norm_linear[1].mapping.targets == [
        "model.language_model.layers.0.mlp.experts.0.gate_proj",
        "model.language_model.layers.0.mlp.experts.0.up_proj",
        "model.language_model.layers.0.mlp.experts.1.gate_proj",
        "model.language_model.layers.0.mlp.experts.1.up_proj",
        "model.language_model.layers.0.mlp.shared_experts.gate_proj",
        "model.language_model.layers.0.mlp.shared_experts.up_proj",
        "model.language_model.layers.0.mlp.gate",
    ]


def test_should_build_adapter_config_when_sparse_attention(monkeypatch):
    monkeypatch.setattr(
        target,
        "json_safe_load",
        lambda _path: {"text_config": {"sparse_attention_config": {"sparse_attention_freq": [True]}}},
    )
    text_config = _make_text_config(num_hidden_layers=1)
    adapter = _adapter(config=_make_config(text_config=text_config), model_path="/tmp/model")

    out = adapter.get_adapter_config_for_subgraph()

    norm_linear = [c for c in out if c.subgraph_type == "norm-linear"]
    # attn norm-linear should include indexer targets
    assert "model.language_model.layers.0.self_attn.indexer.q_proj" in norm_linear[0].mapping.targets
    assert "model.language_model.layers.0.self_attn.indexer.k_proj" in norm_linear[0].mapping.targets


# ---------------------------------------------------------------------------
# Tests: get_ln_fuse_map
# ---------------------------------------------------------------------------


def test_should_return_expected_ln_fuse_map_when_get_ln_fuse_map_called():
    text_config = _make_text_config(num_hidden_layers=2, num_local_experts=4)
    adapter = _adapter(config=_make_config(text_config=text_config), model_path="/tmp/model")

    pre_run_map, ln_fuse_map = adapter.get_ln_fuse_map()

    assert pre_run_map == {"model.language_model.norm": ["lm_head"]}
    assert ln_fuse_map["model.language_model.layers.0.input_layernorm"] == [
        "model.language_model.layers.0.self_attn.q_proj",
        "model.language_model.layers.0.self_attn.k_proj",
        "model.language_model.layers.0.self_attn.v_proj",
    ]
    post_targets = ln_fuse_map["model.language_model.layers.1.post_attention_layernorm"]
    assert "model.language_model.layers.1.mlp.gate" in post_targets
    assert "model.language_model.layers.1.mlp.shared_experts.gate_proj" in post_targets
    assert "model.language_model.layers.1.mlp.experts.3.up_proj" in post_targets


# ---------------------------------------------------------------------------
# Tests: get_bake_names
# ---------------------------------------------------------------------------


def test_should_return_empty_lists_when_get_bake_names_called():
    adapter = _adapter()
    first, second = adapter.get_bake_names()
    assert first == []
    assert second == []


# ---------------------------------------------------------------------------
# Tests: enable_kv_cache
# ---------------------------------------------------------------------------


def test_should_toggle_kv_cache_when_enable_kv_cache_called():
    model = SimpleNamespace(config=SimpleNamespace(use_cache=False))
    adapter = _adapter()
    adapter.enable_kv_cache(model, True)
    assert model.config.use_cache is True
    adapter.enable_kv_cache(model, False)
    assert model.config.use_cache is False


# ---------------------------------------------------------------------------
# Tests: ascendv1_save_postprocess
# ---------------------------------------------------------------------------


def test_should_export_dspark_when_save_postprocess_called():
    model = MagicMock()
    adapter = _adapter(_model_path="/tmp/model")
    with patch("msmodelslim.model.minimax_m3.model_adapter.export_dspark") as export_dspark:
        adapter.ascendv1_save_postprocess(model, "/tmp/save")
    export_dspark.assert_called_once_with("/tmp/model", "/tmp/save")


def test_should_mark_indexer_int8_dynamic_when_indexer_q_is_quantized(tmp_path):
    model = nn.Module()
    indexer = nn.Module()
    indexer.fa_q = _make_dynamic_per_token_quantizer()
    model.add_module("indexer", indexer)
    description_path = tmp_path / "quant_model_description.json"
    description_path.write_text(json.dumps({"model_quant_type": "W8A8"}), encoding="utf-8")

    adapter = _adapter(_model_path="/tmp/model")
    with patch("msmodelslim.model.minimax_m3.model_adapter.export_dspark"):
        adapter.ascendv1_save_postprocess(model, str(tmp_path))

    description = json.loads(description_path.read_text(encoding="utf-8"))
    assert description["indexer_quant_type"] == "INT8_DYNAMIC"


def test_should_not_mark_indexer_int8_dynamic_for_non_indexer_quantizer(tmp_path):
    model = nn.Module()
    model.fa_q = _make_dynamic_per_token_quantizer()
    description_path = tmp_path / "quant_model_description.json"
    description_path.write_text(json.dumps({"model_quant_type": "W8A8"}), encoding="utf-8")

    adapter = _adapter(_model_path="/tmp/model")
    with patch("msmodelslim.model.minimax_m3.model_adapter.export_dspark"):
        adapter.ascendv1_save_postprocess(model, str(tmp_path))

    description = json.loads(description_path.read_text(encoding="utf-8"))
    assert "indexer_quant_type" not in description


# ---------------------------------------------------------------------------
# Tests: ascendv1_save_module_preprocess — prefix renaming
# ---------------------------------------------------------------------------


def test_should_expand_vit_prefix_when_save_preprocess_given_vit_layer():
    adapter = _adapter(config=_make_config())
    prefix, module = adapter.ascendv1_save_module_preprocess(
        "model.vision_tower.layers.0", nn.Linear(10, 10), MagicMock()
    )
    # model.vision_tower. 先归一为 vision_tower.，再套用 vision_model.encoder 嵌套规则
    assert prefix == "vision_tower.vision_model.encoder.layers.0"


def test_should_expand_vit_patch_embedding_when_save_preprocess_given_vit_embeddings():
    adapter = _adapter(config=_make_config())
    prefix, module = adapter.ascendv1_save_module_preprocess(
        "vision_tower.embeddings.proj.0", nn.Linear(10, 10), MagicMock()
    )
    assert prefix == "vision_tower.vision_model.embeddings.patch_embedding.0"


def test_should_expand_vit_pre_layrnorm_when_save_preprocess_given_vit_pre_layrnorm():
    adapter = _adapter(config=_make_config())
    prefix, module = adapter.ascendv1_save_module_preprocess(
        "vision_tower.pre_layrnorm", nn.Linear(10, 10), MagicMock()
    )
    assert prefix == "vision_tower.vision_model.pre_layrnorm"


def test_should_rename_lm_head_when_save_preprocess_given_lm_head():
    adapter = _adapter(config=_make_config())
    prefix, module = adapter.ascendv1_save_module_preprocess("lm_head", nn.Linear(10, 10), MagicMock())
    assert prefix == "language_model.lm_head"


def test_should_rename_indexer_q_proj_when_save_preprocess_given_indexer():
    adapter = _adapter(config=_make_config())
    prefix, module = adapter.ascendv1_save_module_preprocess(
        "language_model.model.layers.0.self_attn.indexer.q_proj",
        nn.Linear(10, 10),
        MagicMock(),
    )
    assert prefix == "language_model.model.layers.0.self_attn.index_q_proj"


def test_should_rename_indexer_k_proj_when_save_preprocess_given_indexer():
    adapter = _adapter(config=_make_config())
    prefix, module = adapter.ascendv1_save_module_preprocess(
        "language_model.model.layers.0.self_attn.indexer.k_proj",
        nn.Linear(10, 10),
        MagicMock(),
    )
    assert prefix == "language_model.model.layers.0.self_attn.index_k_proj"


def test_should_rename_multi_modal_projector_merge_linear_1_when_save_preprocess():
    adapter = _adapter(config=_make_config())
    prefix, module = adapter.ascendv1_save_module_preprocess(
        "multi_modal_projector.merge_linear_1", nn.Linear(10, 10), MagicMock()
    )
    assert prefix == "patch_merge_mlp.linear_1"


def test_should_rename_multi_modal_projector_merge_linear_2_when_save_preprocess():
    adapter = _adapter(config=_make_config())
    prefix, module = adapter.ascendv1_save_module_preprocess(
        "multi_modal_projector.merge_linear_2", nn.Linear(10, 10), MagicMock()
    )
    assert prefix == "patch_merge_mlp.linear_2"


def test_should_rename_moe_expert_when_save_preprocess_given_moe_layer():
    text_config = _make_text_config(mlp_layer_types=["sparse", "dense"])
    adapter = _adapter(config=_make_config(text_config=text_config))

    prefix, module = adapter.ascendv1_save_module_preprocess(
        "language_model.model.layers.0.mlp.experts.0.gate_proj",
        nn.Linear(10, 10),
        MagicMock(),
    )
    assert prefix == "language_model.model.layers.0.block_sparse_moe.experts.0.w1"

    prefix, module = adapter.ascendv1_save_module_preprocess(
        "language_model.model.layers.0.mlp.experts.0.up_proj",
        nn.Linear(10, 10),
        MagicMock(),
    )
    assert prefix == "language_model.model.layers.0.block_sparse_moe.experts.0.w3"

    prefix, module = adapter.ascendv1_save_module_preprocess(
        "language_model.model.layers.0.mlp.experts.0.down_proj",
        nn.Linear(10, 10),
        MagicMock(),
    )
    assert prefix == "language_model.model.layers.0.block_sparse_moe.experts.0.w2"


def test_should_skip_moe_rename_when_dense_layer():
    text_config = _make_text_config(mlp_layer_types=["sparse", "dense"])
    adapter = _adapter(config=_make_config(text_config=text_config))

    prefix, module = adapter.ascendv1_save_module_preprocess(
        "language_model.model.layers.1.mlp.gate_proj", nn.Linear(10, 10), MagicMock()
    )
    # Layer 1 is dense -> no rename
    assert prefix == "language_model.model.layers.1.mlp.gate_proj"


def test_should_rename_model_language_model_prefix():
    adapter = _adapter(config=_make_config())
    prefix, module = adapter.ascendv1_save_module_preprocess(
        "model.language_model.layers.0.self_attn.q_proj.weight",
        nn.Linear(10, 10),
        MagicMock(),
    )
    assert prefix == "language_model.model.layers.0.self_attn.q_proj.weight"


# ---------------------------------------------------------------------------
# Tests: ascendv1_save_module_preprocess — RMSNorm conversion
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """命名与 transformers 的 RMSNorm 一致，触发 ascendv1_save_module_preprocess 中的类型名匹配"""

    def __init__(self, dim=8):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim) * 2.0)
        self.variance_epsilon = 1e-6


class RMSNormBias(nn.Module):
    """同上，匹配 RMSNormBias 类型名"""

    def __init__(self, dim=8):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim) * 2.0)
        self.variance_epsilon = 1e-6


def test_should_convert_rmsnorm_when_save_preprocess_given_rmsnorm():
    adapter = _adapter(config=_make_config())
    module = RMSNorm(dim=8)

    prefix, processed = adapter.ascendv1_save_module_preprocess("input_layernorm", module, MagicMock())

    assert type(processed).__name__ == "MiniMaxM3VLRMSNorm"
    # weight should be original - 1 (since _StandardRMSNorm stores w+1, save preprocess subtracts 1)
    assert torch.allclose(processed.weight.data.float(), torch.ones(8))


def test_should_convert_rmsnorm_bias_when_save_preprocess_given_rmsnorm_bias():
    adapter = _adapter(config=_make_config())
    module = RMSNormBias(dim=8)

    prefix, processed = adapter.ascendv1_save_module_preprocess("input_layernorm", module, MagicMock())

    assert type(processed).__name__ == "MiniMaxM3VLRMSNorm"
    assert torch.allclose(processed.weight.data.float(), torch.ones(8))


# ---------------------------------------------------------------------------
# Tests: _load_output_weight_map
# ---------------------------------------------------------------------------


def test_should_return_empty_map_when_no_save_directory(monkeypatch):
    monkeypatch.setattr(os.path, "exists", lambda _path: False)
    adapter = _adapter()
    weight_map, index_path = adapter._load_output_weight_map("/tmp/save")
    assert weight_map["metadata"]["total_size"] == 0
    assert weight_map["weight_map"] == {}


def test_should_return_index_content_when_index_exists(monkeypatch):
    fake_data = {"metadata": {"total_size": 1024}, "weight_map": {"w1": "shard1"}}
    monkeypatch.setattr(os.path, "exists", lambda _path: True)
    monkeypatch.setattr(target, "json_safe_load", lambda _path: fake_data)
    adapter = _adapter()
    weight_map, _ = adapter._load_output_weight_map("/tmp/save")
    assert weight_map["metadata"]["total_size"] == 1024
    assert "w1" in weight_map["weight_map"]


def test_should_scan_single_file_when_no_index(monkeypatch):
    class FakeHandle:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def keys(self):
            return ["w1", "w2"]

    monkeypatch.setattr(os.path, "exists", lambda p: p.endswith("safetensors"))
    monkeypatch.setattr(target, "safe_open", lambda *a, **kw: FakeHandle())
    monkeypatch.setattr(os.path, "getsize", lambda _: 512)
    adapter = _adapter()
    weight_map, _ = adapter._load_output_weight_map("/tmp/save")
    assert weight_map["metadata"]["total_size"] == 512
    assert set(weight_map["weight_map"].keys()) == {"w1", "w2"}


# ---------------------------------------------------------------------------
# Tests: generate_model_visit
# ---------------------------------------------------------------------------


def _make_fake_model(num_layers=2):
    """Build a model-like SimpleNamespace mimic."""
    layers = nn.ModuleList()
    for i in range(num_layers):
        layer = nn.Linear(2, 2)
        layers.append(layer)
    language_model = SimpleNamespace(
        layers=layers,
        embed_tokens=nn.Linear(2, 2),
        rotary_emb=MagicMock(return_value=MagicMock()),
        norm=nn.Linear(2, 2),
    )
    return SimpleNamespace(
        model=SimpleNamespace(
            vision_tower=nn.Linear(2, 2),
            language_model=language_model,
        ),
        config=SimpleNamespace(
            text_config=SimpleNamespace(hidden_size=2, num_hidden_layers=num_layers),
            image_token_id=200025,
        ),
    )


def test_should_yield_vision_tower_and_decoder_layers_when_generate_model_visit_called(
    monkeypatch,
):
    text_config = _make_text_config(num_hidden_layers=2)
    config = _make_config(text_config=text_config)
    adapter = _adapter(config=config, model_path="/tmp/model")

    model = _make_fake_model(num_layers=2)

    # Mock the internal loading to avoid checkpoint access
    monkeypatch.setattr(
        adapter,
        "_load_decoder_if_not_exist",
        lambda model, name, idx: model.model.language_model.layers[idx],
    )

    requests = list(adapter.generate_model_visit(model))

    assert len(requests) == 3
    assert requests[0].name == "vision_tower"
    assert requests[1].name == "model.language_model.layers.0"
    assert requests[2].name == "model.language_model.layers.1"
    assert all(isinstance(r, ProcessRequest) for r in requests)


def test_should_skip_vision_tower_when_generate_model_forward_given_text_only(
    monkeypatch,
):
    text_config = _make_text_config(num_hidden_layers=1)
    config = _make_config(text_config=text_config)
    adapter = _adapter(config=config, model_path="/tmp/model")

    model = _make_fake_model(num_layers=1)
    model.model.language_model.embed_tokens = nn.Embedding(8, 2)

    monkeypatch.setattr(
        adapter,
        "_load_decoder_if_not_exist",
        lambda model, name, idx: model.model.language_model.layers[idx],
    )

    from transformers import masking_utils

    mask_calls = []

    def _fake_create_causal_mask(**kwargs):
        mask_calls.append(kwargs)
        return "causal_mask"

    monkeypatch.setattr(masking_utils, "create_causal_mask", _fake_create_causal_mask)

    sample = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "attention_mask": torch.ones((1, 3), dtype=torch.long),
    }

    generator = adapter.generate_model_forward(model, sample)
    request = next(generator)

    # Text-only calibration must go straight to the decoder layers instead of
    # emitting an empty-argument vision_tower step (which has no forward output).
    assert request.name == "model.language_model.layers.0"
    assert request.args[0].shape == (1, 3, 2)

    # 纯文本路径下 create_causal_mask 仍应收到文本嵌入。
    assert len(mask_calls) == 1
    assert mask_calls[0]["config"] is model.config.text_config
    assert any(isinstance(value, torch.Tensor) and value.shape == (1, 3, 2) for value in mask_calls[0].values())

    with pytest.raises(StopIteration):
        generator.send(torch.randn(1, 3, 2))


def test_should_raise_when_generate_model_forward_given_images():
    text_config = _make_text_config(num_hidden_layers=1)
    config = _make_config(text_config=text_config)
    adapter = _adapter(config=config, model_path="/tmp/model")

    model = _make_fake_model(num_layers=1)

    sample = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "attention_mask": torch.ones((1, 3), dtype=torch.long),
        "pixel_values": torch.randn(4, 3),
        "image_grid_thw": torch.tensor([[1, 2, 2]]),
    }

    # 图像校准尚未支持，带图样本必须显式报错，不能静默产出空请求。
    generator = adapter.generate_model_forward(model, sample)
    with pytest.raises(UnsupportedError, match="does not support image calibration"):
        next(generator)


# ---------------------------------------------------------------------------
# Tests: online checkpoint dequantization
# ---------------------------------------------------------------------------


def _bf16_adapter():
    return _adapter(
        model_path="/tmp/model",
        config=_make_config(text_config=_make_text_config(torch_dtype=torch.bfloat16)),
    )


def test_should_dequantize_nvfp4_group_before_remap_when_loading_native_checkpoint():
    prefix = "language_model.model.layers.3.block_sparse_moe.experts.0.w1"
    packed = torch.randint(0, 256, (4, 8), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    scale = torch.linspace(0.01, 0.04, 4).reshape(4, 1)
    global_scale = torch.tensor([0.5], dtype=torch.float32)
    raw = {
        prefix + ".weight_packed": packed,
        prefix + ".weight_scale": scale,
        prefix + ".weight_global_scale": global_scale,
        prefix + ".input_global_scale": torch.tensor([1.0], dtype=torch.float32),
    }
    expected = target.nvfp4_ct.weight_dequant(packed, scale, global_scale, group_size=16).to(torch.bfloat16)

    _bf16_adapter()._dequantize_loaded_weights(raw)

    assert set(raw) == {prefix + ".weight"}
    assert raw[prefix + ".weight"].dtype == torch.bfloat16
    assert torch.equal(raw[prefix + ".weight"], expected)


def test_should_detect_native_nvfp4_text_layers(monkeypatch):
    adapter = _adapter()
    monkeypatch.setattr(
        adapter,
        "_get_weight_map",
        lambda: {
            "language_model.model.layers.3.block_sparse_moe.experts.0.w1.weight_packed": "shard-1.safetensors",
            "language_model.model.layers.0.input_layernorm.weight": "shard-2.safetensors",
        },
    )

    assert adapter._has_nvfp4_text_layers() is True


def test_should_skip_online_dequantization_when_weights_are_already_bf16():
    key = "language_model.model.layers.0.self_attn.q_proj.weight"
    weight = torch.randn(4, 8, dtype=torch.bfloat16)
    raw = {key: weight}

    _bf16_adapter()._dequantize_loaded_weights(raw)

    assert set(raw) == {key}
    assert raw[key] is weight


def test_should_raise_when_nvfp4_group_is_incomplete():
    prefix = "language_model.model.layers.3.block_sparse_moe.experts.0.w1"
    raw = {
        prefix + ".weight_packed": torch.zeros((4, 8), dtype=torch.uint8),
        prefix + ".weight_global_scale": torch.tensor([1.0], dtype=torch.float32),
    }

    with pytest.raises(InvalidModelError, match="Incomplete NVFP4 tensor group"):
        _bf16_adapter()._dequantize_loaded_weights(raw)


# ---------------------------------------------------------------------------
# Tests: _remap_layer_weights
# ---------------------------------------------------------------------------


def _make_raw_weight(key, shape=(8, 8)):
    return {key: torch.randn(*shape)}


def _weights_for_moe_layer():
    weights = {}
    prefix = "language_model.model.layers.0.block_sparse_moe"
    # e_score_correction_bias
    weights[f"{prefix}.e_score_correction_bias"] = torch.randn(4)
    # shared_experts
    weights[f"{prefix}.shared_experts.gate_proj.weight"] = torch.randn(8, 8)
    weights[f"{prefix}.shared_experts.up_proj.weight"] = torch.randn(8, 8)
    # experts
    weights[f"{prefix}.experts.0.w1.weight"] = torch.randn(8, 8)
    weights[f"{prefix}.experts.0.w3.weight"] = torch.randn(8, 8)
    weights[f"{prefix}.experts.0.w2.weight"] = torch.randn(8, 8)
    return prefix, weights


def test_should_remap_e_score_correction_bias_when_remap_layer_weights_given_moe_layer():
    prefix, raw = _weights_for_moe_layer()
    state_dict = target.MiniMaxM3ModelAdapter._remap_layer_weights(raw, 0)
    assert "mlp.gate.e_score_correction_bias" in state_dict
    # mlp.e_score_correction_bias should NOT be in state_dict anymore
    assert "mlp.e_score_correction_bias" not in state_dict


def test_should_pack_shared_experts_when_remap_layer_weights_given_moe_layer():
    prefix, raw = _weights_for_moe_layer()
    state_dict = target.MiniMaxM3ModelAdapter._remap_layer_weights(raw, 0)
    assert "mlp.shared_experts.gate_up_proj.weight" in state_dict
    assert "mlp.shared_experts.gate_proj.weight" not in state_dict
    assert "mlp.shared_experts.up_proj.weight" not in state_dict


def test_should_pack_expert_gate_up_when_remap_layer_weights_given_moe_layer():
    prefix, raw = _weights_for_moe_layer()
    state_dict = target.MiniMaxM3ModelAdapter._remap_layer_weights(raw, 0)
    assert "mlp.experts.gate_up_proj" in state_dict
    assert state_dict["mlp.experts.gate_up_proj"].ndim == 3  # [num_experts, 2*inter, hidden]

    assert "mlp.experts.down_proj" in state_dict
    assert state_dict["mlp.experts.down_proj"].ndim == 3  # [num_experts, hidden, inter]


def test_should_remap_indexer_q_proj_when_remap_layer_weights_given_ckpt_prefix():
    raw = {"language_model.model.layers.0.self_attn.index_q_proj.weight": torch.randn(8, 8)}
    state_dict = target.MiniMaxM3ModelAdapter._remap_layer_weights(raw, 0)
    assert "self_attn.indexer.q_proj.weight" in state_dict
    assert "self_attn.index_q_proj.weight" not in state_dict


def test_should_remap_indexer_k_proj_when_remap_layer_weights_given_ckpt_prefix():
    raw = {"language_model.model.layers.0.self_attn.index_k_proj.weight": torch.randn(8, 8)}
    state_dict = target.MiniMaxM3ModelAdapter._remap_layer_weights(raw, 0)
    assert "self_attn.indexer.k_proj.weight" in state_dict


def test_should_remap_indexer_q_norm_when_remap_layer_weights_given_ckpt_prefix():
    raw = {"language_model.model.layers.0.self_attn.index_q_norm.weight": torch.randn(8)}
    state_dict = target.MiniMaxM3ModelAdapter._remap_layer_weights(raw, 0)
    assert "self_attn.indexer.q_norm.weight" in state_dict


def test_should_remap_indexer_k_norm_when_remap_layer_weights_given_ckpt_prefix():
    raw = {"language_model.model.layers.0.self_attn.index_k_norm.weight": torch.randn(8)}
    state_dict = target.MiniMaxM3ModelAdapter._remap_layer_weights(raw, 0)
    assert "self_attn.indexer.k_norm.weight" in state_dict


# ---------------------------------------------------------------------------
# Tests: Expert Parallelism (EP)
# ---------------------------------------------------------------------------

EP_NUM_EXPERTS = 8
EP_CKPT_PREFIX = "language_model.model.layers.0"


def _make_ep_text_config(**kwargs):
    defaults = dict(
        hidden_size=8,
        intermediate_size=4,
        shared_intermediate_size=4,
        num_local_experts=EP_NUM_EXPERTS,
        num_experts_per_tok=2,
        swiglu_alpha=1.702,
        swiglu_limit=7.0,
        routed_scaling_factor=1.0,
        num_hidden_layers=1,
        mlp_layer_types=["sparse"],
    )
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


def _raw_moe_weights(num_experts=EP_NUM_EXPERTS, prefix=EP_CKPT_PREFIX):
    weights = {
        f"{prefix}.block_sparse_moe.gate.weight": torch.randn(num_experts, 8),
        f"{prefix}.block_sparse_moe.e_score_correction_bias": torch.randn(num_experts),
        f"{prefix}.block_sparse_moe.shared_experts.gate_proj.weight": torch.randn(4, 8),
        f"{prefix}.block_sparse_moe.shared_experts.up_proj.weight": torch.randn(4, 8),
        f"{prefix}.block_sparse_moe.shared_experts.down_proj.weight": torch.randn(8, 4),
    }
    for expert_idx in range(num_experts):
        weights[f"{prefix}.block_sparse_moe.experts.{expert_idx}.w1.weight"] = torch.randn(4, 8)
        weights[f"{prefix}.block_sparse_moe.experts.{expert_idx}.w3.weight"] = torch.randn(4, 8)
        weights[f"{prefix}.block_sparse_moe.experts.{expert_idx}.w2.weight"] = torch.randn(8, 4)
    return weights


def _local_expert_ids(block):
    return [idx for idx, expert in enumerate(block.experts) if expert is not None]


def test_should_materialize_all_experts_when_single_process():
    block = UnstackedM3MoeBlock(_make_ep_text_config(), dtype=torch.float32)

    assert block.ep_size == 1
    assert block.get_expert_range() == (0, EP_NUM_EXPERTS)
    assert len(block.experts) == EP_NUM_EXPERTS
    assert _local_expert_ids(block) == list(range(EP_NUM_EXPERTS))


def test_should_materialize_local_experts_only_when_ep_active():
    with patch.object(ep_moe_utils, "resolve_expert_ep_range", return_value=(2, 1, 4, 8)):
        block = UnstackedM3MoeBlock(_make_ep_text_config(), dtype=torch.float32)

    assert block.ep_size == 2
    assert block.get_expert_range() == (4, 8)
    assert len(block.experts) == EP_NUM_EXPERTS
    assert _local_expert_ids(block) == [4, 5, 6, 7]


def test_should_not_register_parameters_for_non_local_experts_when_ep_active():
    with patch.object(ep_moe_utils, "resolve_expert_ep_range", return_value=(2, 0, 0, 4)):
        block = UnstackedM3MoeBlock(_make_ep_text_config(), dtype=torch.float32)

    expert_param_ids = {int(name.split(".")[1]) for name, _ in block.named_parameters() if name.startswith("experts.")}
    assert expert_param_ids == {0, 1, 2, 3}


def test_should_accept_explicit_expert_range():
    block = UnstackedM3MoeBlock(_make_ep_text_config(), expert_range=(2, 6), dtype=torch.float32)

    assert block.get_expert_range() == (2, 6)
    assert _local_expert_ids(block) == [2, 3, 4, 5]


def test_should_raise_when_explicit_expert_range_out_of_bounds():
    with pytest.raises(SchemaValidateError):
        UnstackedM3MoeBlock(
            _make_ep_text_config(),
            expert_range=(4, EP_NUM_EXPERTS + 1),
            dtype=torch.float32,
        )


def test_should_emit_only_local_expert_keys_when_remapping_with_ep():
    state_dict = MiniMaxM3ModelAdapter._remap_layer_weights(_raw_moe_weights(), 0, expert_range=(4, 8))

    expert_ids = {
        int(key.split(".")[2]) for key in state_dict if key.startswith("mlp.experts.") and key.split(".")[2].isdigit()
    }
    assert expert_ids == {4, 5, 6, 7}
    assert "mlp.experts.gate_up_proj" not in state_dict
    assert "mlp.experts.down_proj" not in state_dict
    assert "mlp.e_score_correction_bias" in state_dict
    assert "mlp.gate.e_score_correction_bias" not in state_dict
    # Shared experts stay unstacked under EP.
    assert "mlp.shared_experts.gate_proj.weight" in state_dict
    assert "mlp.shared_experts.up_proj.weight" in state_dict
    assert "mlp.shared_experts.gate_up_proj.weight" not in state_dict


def test_should_pack_full_experts_when_remapping_without_ep():
    state_dict = MiniMaxM3ModelAdapter._remap_layer_weights(_raw_moe_weights(), 0)

    assert state_dict["mlp.experts.gate_up_proj"].shape == (EP_NUM_EXPERTS, 8, 8)
    assert state_dict["mlp.experts.down_proj"].shape == (EP_NUM_EXPERTS, 8, 4)
    assert "mlp.gate.e_score_correction_bias" in state_dict


def test_should_load_ep_state_dict_into_sharded_block():
    raw_weights = _raw_moe_weights()
    state_dict = MiniMaxM3ModelAdapter._remap_layer_weights(raw_weights, 0, expert_range=(4, 8))
    block = UnstackedM3MoeBlock(_make_ep_text_config(), expert_range=(4, 8), dtype=torch.float32)

    # The remapped keys are relative to the decoder layer ("mlp." prefix); the
    # standalone block expects them relative to itself.
    block_state = {key[len("mlp.") :]: value for key, value in state_dict.items() if key.startswith("mlp.")}
    missing, unexpected = block.load_state_dict(block_state, strict=False)

    assert not unexpected
    assert not missing
    torch.testing.assert_close(
        block.experts[4].gate_proj.weight,
        raw_weights[f"{EP_CKPT_PREFIX}.block_sparse_moe.experts.4.w1.weight"],
    )
    torch.testing.assert_close(
        block.experts[7].down_proj.weight,
        raw_weights[f"{EP_CKPT_PREFIX}.block_sparse_moe.experts.7.w2.weight"],
    )


def test_should_only_list_local_experts_in_subgraph_mapping_when_ep_active():
    adapter = MiniMaxM3ModelAdapter.__new__(MiniMaxM3ModelAdapter)
    adapter.model_path = os.path.join(tempfile.gettempdir(), "msmodelslim_ut_no_model")
    adapter.config = SimpleNamespace(text_config=_make_ep_text_config())

    with patch.object(target, "resolve_expert_ep_range", return_value=(2, 1, 4, 8)):
        configs = adapter.get_adapter_config_for_subgraph()

    mapping_targets = [item for config in configs for item in (config.mapping.targets or [])]
    expert_ids = {int(item.split(".experts.")[1].split(".")[0]) for item in mapping_targets if ".experts." in item}
    assert expert_ids == {4, 5, 6, 7}


def _ep_forward_worker(rank, world_size, init_file):
    torch.set_num_threads(1)
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        cfg = _make_ep_text_config()

        # Reference: a single-process block holding every expert.
        with patch.object(
            ep_moe_utils,
            "resolve_expert_ep_range",
            return_value=(1, 0, 0, EP_NUM_EXPERTS),
        ):
            reference_block = UnstackedM3MoeBlock(cfg, dtype=torch.float32)
        reference_state = reference_block.state_dict()

        torch.manual_seed(2026)
        hidden_states = torch.randn(1, 1, cfg.hidden_size)
        reference = reference_block(hidden_states.clone())

        # Candidate: this rank only materializes its local expert shard.
        experts_per_rank = EP_NUM_EXPERTS // world_size
        local_start = rank * experts_per_rank
        local_end = local_start + experts_per_rank
        with patch.object(
            ep_moe_utils,
            "resolve_expert_ep_range",
            return_value=(world_size, rank, local_start, local_end),
        ):
            sharded_block = UnstackedM3MoeBlock(cfg, dtype=torch.float32)
        sharded_block.load_state_dict(reference_state, strict=False)

        output = sharded_block(hidden_states.clone())
        assert torch.allclose(output, reference, atol=1e-5, rtol=1e-4), (
            f"rank {rank} output diverges from the full-expert reference: "
            f"max abs diff {(output - reference).abs().max().item():.3e}"
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    os.name == "nt" or not dist.is_gloo_available(),
    reason="gloo with the fork start method is required for the EP forward test",
)
def test_should_match_full_block_output_when_ep_forward_uses_two_ranks(tmp_path):
    init_file = str(tmp_path / "gloo_init")
    mp.start_processes(
        _ep_forward_worker,
        args=(2, init_file),
        nprocs=2,
        join=True,
        start_method="fork",
    )


# ---------------------------------------------------------------------------
# Tests: AscendV1 FLOAT input support
# ---------------------------------------------------------------------------


def _write_ascendv1_index(directory, weight_map, description=None):
    (directory / "quant_model_weights.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )
    if description is not None:
        (directory / "quant_model_description.json").write_text(json.dumps(description), encoding="utf-8")


def test_should_detect_ascendv1_float_input_when_only_quant_index_exists(tmp_path):
    _write_ascendv1_index(
        tmp_path,
        {"language_model.model.embed_tokens.weight": "quant_model_weights-00001-of-00001.safetensors"},
        {
            "version": "1.0.0",
            "group_size": 0,
            "metadata": {},
            "optional": {},
            "a.weight": "FLOAT",
        },
    )
    adapter = _adapter(model_path=str(tmp_path))

    assert adapter._is_ascendv1_float_input() is True
    assert adapter._get_weight_map() == {
        "language_model.model.embed_tokens.weight": "quant_model_weights-00001-of-00001.safetensors"
    }


def test_should_reject_non_float_ascendv1_input(tmp_path):
    _write_ascendv1_index(
        tmp_path,
        {"a.weight": "quant_model_weights-00001-of-00001.safetensors"},
        {"version": "1.0.0", "a.weight": "W8A8"},
    )
    adapter = _adapter(model_path=str(tmp_path))

    with pytest.raises(InvalidModelError):
        adapter._is_ascendv1_float_input()


def test_should_prefer_hf_index_when_both_indexes_exist(tmp_path):
    _write_ascendv1_index(
        tmp_path,
        {"a.weight": "quant_model_weights-00001-of-00001.safetensors"},
        {"version": "1.0.0", "a.weight": "FLOAT"},
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"b.weight": "model-00001-of-00001.safetensors"}}),
        encoding="utf-8",
    )
    adapter = _adapter(model_path=str(tmp_path))

    assert adapter._is_ascendv1_float_input() is False
    assert adapter._get_weight_map() == {"b.weight": "model-00001-of-00001.safetensors"}


class _AscendV1TinyModel(nn.Module):
    """Small module tree mirroring the MiniMax-M3 in-memory submodule names."""

    def __init__(self):
        super().__init__()
        self.lm_head = nn.Linear(2, 2, bias=False)
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Embedding(2, 2)
        self.model.multi_modal_projector = nn.Module()
        self.model.multi_modal_projector.linear_1 = nn.Linear(2, 2)
        self.model.multi_modal_projector.merge_linear_1 = nn.Linear(2, 2)
        self.model.vision_tower = nn.Module()
        self.model.vision_tower.embeddings = nn.Module()
        self.model.vision_tower.embeddings.proj = nn.Conv3d(1, 2, 1)
        self.model.vision_tower.pre_layrnorm = nn.LayerNorm(2)
        self.model.vision_tower.layers = nn.ModuleList([nn.Module()])
        self.model.vision_tower.layers[0].self_attn = nn.Module()
        self.model.vision_tower.layers[0].self_attn.q_proj = nn.Linear(2, 2)


def test_should_map_in_memory_names_to_ascendv1_keys():
    adapter = _adapter(config=_make_config())
    model = _AscendV1TinyModel()

    expected = {
        "lm_head.weight": "language_model.lm_head.weight",
        "model.language_model.embed_tokens.weight": "language_model.model.embed_tokens.weight",
        "model.multi_modal_projector.linear_1.weight": "multi_modal_projector.linear_1.weight",
        "model.multi_modal_projector.merge_linear_1.weight": "patch_merge_mlp.linear_1.weight",
        "model.vision_tower.pre_layrnorm.weight": "vision_tower.vision_model.pre_layrnorm.weight",
        "model.vision_tower.embeddings.proj.weight": ("vision_tower.vision_model.embeddings.patch_embedding.weight"),
        "model.vision_tower.layers.0.self_attn.q_proj.weight": (
            "vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.weight"
        ),
    }
    for param_name, saved_key in expected.items():
        assert adapter._saved_key_for_param(model, param_name) == saved_key


def test_should_rename_full_vision_tower_prefix_in_save_preprocess():
    adapter = _adapter(config=_make_config())
    model = _AscendV1TinyModel()

    prefix, _ = adapter.ascendv1_save_module_preprocess(
        "model.vision_tower.layers.0.self_attn.q_proj",
        model.model.vision_tower.layers[0].self_attn.q_proj,
        model,
    )
    assert prefix == "vision_tower.vision_model.encoder.layers.0.self_attn.q_proj"

    prefix, _ = adapter.ascendv1_save_module_preprocess(
        "model.vision_tower.embeddings.proj",
        model.model.vision_tower.embeddings.proj,
        model,
    )
    assert prefix == "vision_tower.vision_model.embeddings.patch_embedding"


# ---------------------------------------------------------------------------
# Tests: FA3 V activation quantization injection
# ---------------------------------------------------------------------------


def test_should_implement_fa3_quant_adapter_interface():
    assert issubclass(MiniMaxM3ModelAdapter, FA3QuantAdapterInterface)


def test_should_inject_fa3_placeholders_only_into_selected_text_attention():
    class MiniMaxM3VLAttention(nn.Module):
        def forward(self, hidden_states, position_embeddings, attention_mask, **kwargs):
            return hidden_states

    class MiniMaxM3VLIndexer(nn.Module):
        def forward(self, hidden_states, position_embeddings, past_key_values, position_ids):
            return hidden_states

    class TinyLanguageModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Module(), nn.Module()])
            self.layers[0].self_attn = MiniMaxM3VLAttention()
            self.layers[0].self_attn.indexer = MiniMaxM3VLIndexer()
            self.layers[1].self_attn = MiniMaxM3VLAttention()
            self.layers[1].self_attn.indexer = MiniMaxM3VLIndexer()

        def forward(self, *args, **kwargs):
            raise NotImplementedError

    model = TinyLanguageModel()
    adapter = _adapter()
    visited_names = []

    def should_inject(name):
        visited_names.append(name)
        return name.startswith("language_model.layers.0.")

    adapter.inject_fa3_placeholders("language_model", model, should_inject)

    selected = model.layers[0].self_attn
    selected_indexer = selected.indexer
    skipped = model.layers[1].self_attn
    skipped_indexer = skipped.indexer
    assert isinstance(selected.fa_q, FA3QuantPlaceHolder)
    assert isinstance(selected.fa_k, FA3QuantPlaceHolder)
    assert isinstance(selected.fa_v, FA3QuantPlaceHolder)
    assert selected._msmodelslim_fa3_wrapped is True
    assert isinstance(selected_indexer.fa_q, FA3QuantPlaceHolder)
    assert isinstance(selected_indexer.fa_k, FA3QuantPlaceHolder)
    assert not hasattr(selected_indexer, "fa_v")
    assert selected_indexer._msmodelslim_fa3_wrapped is True
    assert not hasattr(skipped, "fa_q")
    assert not hasattr(skipped, "fa_v")
    assert not hasattr(skipped_indexer, "fa_q")
    assert not getattr(skipped, "_msmodelslim_fa3_wrapped", False)
    assert not getattr(skipped_indexer, "_msmodelslim_fa3_wrapped", False)
    assert visited_names == [
        "language_model.layers.0.self_attn",
        "language_model.layers.0.self_attn.indexer",
        "language_model.layers.1.self_attn",
        "language_model.layers.1.self_attn.indexer",
    ]

    wrapped_attention_forward = selected.forward
    wrapped_indexer_forward = selected_indexer.forward
    adapter.inject_fa3_placeholders(
        "language_model",
        model,
        lambda name: name.startswith("language_model.layers.0."),
    )
    assert selected.forward is wrapped_attention_forward
    assert selected_indexer.forward is wrapped_indexer_forward


def test_should_run_fa3_wrapped_attention_forward(monkeypatch):
    class MiniMaxM3VLAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.head_dim = 2
            self.layer_idx = 0
            self.q_proj = nn.Linear(8, 4, bias=False)
            self.k_proj = nn.Linear(8, 4, bias=False)
            self.v_proj = nn.Linear(8, 4, bias=False)
            self.o_proj = nn.Linear(4, 8, bias=False)
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()
            self.indexer = None
            self.config = SimpleNamespace(_attn_implementation="eager")
            self.attention_dropout = 0.0
            self.scaling = self.head_dim**-0.5
            self.training = False

        def forward(self, hidden_states, position_embeddings, attention_mask, **kwargs):
            raise AssertionError("original MiniMax attention forward must be wrapped")

    attention_states = []

    def fake_attention_interface(module, query, key, value, mask, **kwargs):
        attention_states.append((query, key, value, mask))
        return value, None

    class AttentionFunctions:
        @staticmethod
        def get_interface(*args, **kwargs):
            return fake_attention_interface

    monkeypatch.setattr(
        target.m3_modeling,
        "apply_rotary_pos_emb",
        lambda query, key, cos, sin: (query, key),
    )
    monkeypatch.setattr(target.m3_modeling, "ALL_ATTENTION_FUNCTIONS", AttentionFunctions())

    class TinyLanguageModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.Module()
            self.layer.self_attn = MiniMaxM3VLAttention()

        def forward(self, *args, **kwargs):
            raise NotImplementedError

    model = TinyLanguageModel()
    adapter = _adapter()
    adapter.inject_fa3_placeholders("language_model", model, lambda _name: True)

    hidden_states = torch.randn(2, 3, 8)
    position_embeddings = (torch.ones(2, 3, 2), torch.zeros(2, 3, 2))
    output, weights = model.layer.self_attn(
        hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=None,
    )

    assert output.shape == hidden_states.shape
    assert weights is None
    assert len(attention_states) == 1
    query, key, value, mask = attention_states[0]
    assert query.shape == (2, 2, 3, 2)
    assert key.shape == (2, 2, 3, 2)
    assert value.shape == (2, 2, 3, 2)
    assert mask is None


def test_should_implement_attention_analysis_interface():
    adapter = _adapter()

    assert isinstance(adapter, AttentionAnalysisInterface)
    assert adapter.get_attention_module_cls() == "MiniMaxM3VLAttention"

    attention_output = torch.randn(2, 3, 8)
    extractor = adapter.get_attention_output_extractor()
    assert extractor((attention_output, None)) is attention_output
    assert extractor(attention_output) is attention_output


def test_should_match_only_minimax_main_attention_for_attention_mse():
    from msmodelslim.core.quantization_algorithm.analysis.binary_operator.metrics.attention_mse.impl import (
        AttentionMSEAnalysisMethod,
    )

    class MiniMaxM3VLAttention(nn.Module):
        pass

    class MiniMaxM3VLIndexer(nn.Module):
        pass

    class OtherModule(nn.Module):
        pass

    class TinyLanguageModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Module(), nn.Module()])
            self.layers[0].self_attn = MiniMaxM3VLAttention()
            self.layers[0].self_attn.indexer = MiniMaxM3VLIndexer()
            self.layers[1].self_attn = MiniMaxM3VLAttention()
            self.layers[1].self_attn.indexer = MiniMaxM3VLIndexer()
            self.layers[1].mlp = OtherModule()

    method = AttentionMSEAnalysisMethod(adapter=_adapter())
    targets = method.get_target_layers(TinyLanguageModel(), prefix="language_model")

    assert targets == [
        "language_model.layers.0.self_attn",
        "language_model.layers.1.self_attn",
    ]


def test_should_quantize_qkv_after_attention_cache_update(monkeypatch):
    class MiniMaxM3VLAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.head_dim = 2
            self.layer_idx = 0
            self.q_proj = nn.Linear(8, 4, bias=False)
            self.k_proj = nn.Linear(8, 4, bias=False)
            self.v_proj = nn.Linear(8, 4, bias=False)
            self.o_proj = nn.Linear(4, 8, bias=False)
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()
            self.indexer = None
            self.config = SimpleNamespace(_attn_implementation="eager")
            self.attention_dropout = 0.0
            self.scaling = self.head_dim**-0.5
            self.training = False

        def forward(self, hidden_states, position_embeddings, attention_mask, **kwargs):
            raise AssertionError("original MiniMax attention forward must be wrapped")

    events = []

    class RecordingQuantizer(nn.Module):
        def __init__(self, name):
            super().__init__()
            self.name = name

        def forward(self, hidden_states):
            events.append(self.name)
            return hidden_states

    class FakePastKeyValues:
        def update(self, key_states, value_states, layer_idx):
            del layer_idx
            events.append("cache")
            return key_states, value_states

    class AttentionFunctions:
        @staticmethod
        def get_interface(*args, **kwargs):
            return lambda module, query, key, value, mask, **kwargs: (value, None)

    monkeypatch.setattr(
        target.m3_modeling,
        "apply_rotary_pos_emb",
        lambda query, key, cos, sin: (query, key),
    )
    monkeypatch.setattr(target.m3_modeling, "ALL_ATTENTION_FUNCTIONS", AttentionFunctions())

    class TinyLanguageModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.Module()
            self.layer.self_attn = MiniMaxM3VLAttention()

        def forward(self, *args, **kwargs):
            raise NotImplementedError

    model = TinyLanguageModel()
    adapter = _adapter()
    adapter.inject_fa3_placeholders("language_model", model, lambda _name: True)

    attention = model.layer.self_attn
    setattr(attention, "fa_q", RecordingQuantizer("fa_q"))
    setattr(attention, "fa_k", RecordingQuantizer("fa_k"))
    setattr(attention, "fa_v", RecordingQuantizer("fa_v"))

    output, weights = attention(
        torch.randn(2, 3, 8),
        position_embeddings=(torch.ones(2, 3, 2), torch.zeros(2, 3, 2)),
        attention_mask=None,
        past_key_values=FakePastKeyValues(),
    )

    assert output.shape == (2, 3, 8)
    assert weights is None
    assert events == ["cache", "fa_q", "fa_k", "fa_v"]


def test_should_run_fa3_wrapped_indexer_forward(monkeypatch):
    class MiniMaxM3VLIndexer(nn.Module):
        def __init__(self):
            super().__init__()
            self.head_dim = 2
            self.num_heads = 2
            self.block_size = 2
            self.topk_blocks = 2
            self.local_blocks = 0
            self.layer_idx = 0
            self.q_proj = nn.Linear(8, 4, bias=False)
            self.k_proj = nn.Linear(8, 2, bias=False)
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()

        def forward(self, hidden_states, position_embeddings, past_key_values, position_ids):
            raise AssertionError("original Indexer forward must be wrapped")

    events = []

    class RecordingQuantizer(nn.Module):
        def __init__(self, name):
            super().__init__()
            self.name = name

        def forward(self, hidden_states):
            events.append(self.name)
            return hidden_states

    class RecordingIndexCache:
        def update_index(self, idx_k):
            events.append("index_cache")
            return idx_k

    class FakePastKeyValues:
        def __init__(self):
            self.layers = [RecordingIndexCache()]

    monkeypatch.setattr(
        target.m3_modeling,
        "apply_rotary_pos_emb",
        lambda query, key, cos, sin: (query, key),
    )

    class TinyLanguageModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.Module()
            self.layer.indexer = MiniMaxM3VLIndexer()

        def forward(self, *args, **kwargs):
            raise NotImplementedError

    model = TinyLanguageModel()
    adapter = _adapter()
    adapter.inject_fa3_placeholders("language_model", model, lambda _name: True)

    indexer = model.layer.indexer
    setattr(indexer, "fa_q", RecordingQuantizer("fa_q"))
    setattr(indexer, "fa_k", RecordingQuantizer("fa_k"))
    hidden_states = torch.randn(2, 4, 8)
    position_embeddings = (torch.ones(2, 4, 2), torch.zeros(2, 4, 2))
    position_ids = torch.arange(4).unsqueeze(0).expand(2, -1)

    output = indexer(
        hidden_states,
        position_embeddings=position_embeddings,
        past_key_values=FakePastKeyValues(),
        position_ids=position_ids,
    )

    # 上游 build_block_mask 约定输入为 [B, n_idx_heads, Sq, topk]。
    assert output.shape == (2, 2, 4, 2)
    assert events == ["index_cache", "fa_q", "fa_k"]
    assert not hasattr(indexer, "fa_v")
