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

QuaRot rotation validation for the MiniMax-M3.1 adapter.

L0 (static, no checkpoint needed):
    rotation map completeness / shapes / orthogonality / block structure,
    EP-local expert enumeration and the DSpark fc bridge spec.

L1 (algebraic identity, real 5-layer reduced checkpoint):
    every rotation command is applied to a real weight and the linear function
    is preserved: ``(x @ R) @ (W @ R)^T == x @ W^T`` for right rotations and
    ``x @ (R^T W)^T == (x @ W^T) @ R`` for left rotations.  Only 32-column /
    32-row slices are read, so the check stays cheap.
"""
# pylint: disable=no-name-in-module,dangerous-default-value,redefined-outer-name

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors import safe_open

# ---------------------------------------------------------------------------
# transformers.minimax_m3_vl may be missing in older UT environments; install
# the same minimal mocks the adapter unit tests use.
# ---------------------------------------------------------------------------
try:  # pragma: no cover - depends on the transformers version
    import transformers.models.minimax_m3_vl.modeling_minimax_m3_vl  # noqa: F401
except ImportError:  # pragma: no cover
    from torch import nn

    class _MockMiniMaxM3VLDecoderLayer:
        def __init__(self, *args, **kwargs):
            pass

    class _MockMiniMaxM3VLDenseMLP:
        def __init__(self, *args, **kwargs):
            pass

    class _MockMiniMaxM3VLRMSNorm(nn.Module):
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

    from unittest.mock import MagicMock

    _mock_vl = MagicMock()
    _mock_vl.modeling_minimax_m3_vl.MiniMaxM3VLDecoderLayer = _MockMiniMaxM3VLDecoderLayer
    _mock_vl.modeling_minimax_m3_vl.MiniMaxM3VLDenseMLP = _MockMiniMaxM3VLDenseMLP
    _mock_vl.modeling_minimax_m3_vl.MiniMaxM3VLRMSNorm = _MockMiniMaxM3VLRMSNorm
    _mock_vl.modeling_minimax_m3_vl.MiniMaxM3VLSparseMoeBlock = _MockMiniMaxM3VLSparseMoeBlock
    _mock_vl.configuration_minimax_m3_vl.MiniMaxM3VLVisionConfig = _MockMiniMaxM3VLVisionConfig
    _mock_vl.configuration_minimax_m3_vl.MiniMaxM3VLTextConfig = _MockMiniMaxM3VLTextConfig
    sys.modules["transformers.models.minimax_m3_vl"] = _mock_vl
    sys.modules["transformers.models.minimax_m3_vl.modeling_minimax_m3_vl"] = _mock_vl.modeling_minimax_m3_vl
    sys.modules["transformers.models.minimax_m3_vl.configuration_minimax_m3_vl"] = _mock_vl.configuration_minimax_m3_vl

from msmodelslim.model.minimax_m3 import model_adapter as target  # noqa: E402
from msmodelslim.model.minimax_m3.model_adapter import _StandardRMSNorm, MiniMaxM3ModelAdapter  # noqa: E402
from msmodelslim.utils.exception import UnsupportedError  # noqa: E402

TINY5_MODEL = Path(os.environ.get("MINIMAX_M3_TINY5", "/mnt/share/MiniMax-M3.1-Flash-bf16-tiny5"))
HAS_TINY5 = (TINY5_MODEL / "quant_model_weights.safetensors.index.json").exists()
LAYER = "model.language_model.layers.{}"
HIDDEN = 256
HEAD_DIM = 64
NUM_LAYERS = 5
NUM_EXPERTS = 8
MOE_FREQ = [0, 0, 0, 1, 1]
SPARSE_FREQ = [1, 1, 1, 1, 1]


def _ns(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{k: _ns(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_ns(v) for v in value]
    return value


def _write_sparse_config(model_path: Path, sparse_freq=SPARSE_FREQ):
    (model_path / "config.json").write_text(
        json.dumps({"text_config": {"sparse_attention_config": {"sparse_attention_freq": list(sparse_freq)}}}),
        encoding="utf-8",
    )


def _make_adapter(model_path: Path, text_config: SimpleNamespace) -> MiniMaxM3ModelAdapter:
    adapter = MiniMaxM3ModelAdapter.__new__(MiniMaxM3ModelAdapter)
    adapter.config = SimpleNamespace(text_config=text_config)
    adapter.model_path = model_path
    return adapter


def _small_text_config(**kwargs) -> SimpleNamespace:
    defaults = dict(
        hidden_size=HIDDEN,
        intermediate_size=64,
        shared_intermediate_size=64,
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=HEAD_DIM,
        num_local_experts=NUM_EXPERTS,
        moe_layer_freq=list(MOE_FREQ),
        sparse_attention_config=SimpleNamespace(sparse_attention_freq=list(SPARSE_FREQ)),
    )
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


@pytest.fixture
def adapter(tmp_path):
    _write_sparse_config(tmp_path)
    return _make_adapter(tmp_path, _small_text_config())


def _expected_maps(text_config, sparse_freq):
    """Expected right/left global targets for the small config."""
    right = {"lm_head"}
    left = set()
    right_uv = set()
    left_uv = set()
    expert_start, expert_end = 0, text_config.num_local_experts
    for layer_idx in range(text_config.num_hidden_layers):
        layer = LAYER.format(layer_idx)
        right.update({f"{layer}.self_attn.q_proj", f"{layer}.self_attn.k_proj", f"{layer}.self_attn.v_proj"})
        if sparse_freq[layer_idx]:
            right.update({f"{layer}.self_attn.indexer.q_proj", f"{layer}.self_attn.indexer.k_proj"})
        left.add(f"{layer}.self_attn.o_proj")
        right_uv.add(f"{layer}.self_attn.o_proj")
        left_uv.add(f"{layer}.self_attn.v_proj")
        if text_config.moe_layer_freq[layer_idx]:
            right.update(
                {
                    f"{layer}.mlp.gate",
                    f"{layer}.mlp.shared_experts.gate_proj",
                    f"{layer}.mlp.shared_experts.up_proj",
                }
            )
            left.add(f"{layer}.mlp.shared_experts.down_proj")
            for expert_idx in range(expert_start, expert_end):
                expert = f"{layer}.mlp.experts.{expert_idx}"
                right.update({f"{expert}.gate_proj", f"{expert}.up_proj"})
                left.add(f"{expert}.down_proj")
        else:
            right.update({f"{layer}.mlp.gate_proj", f"{layer}.mlp.up_proj"})
            left.add(f"{layer}.mlp.down_proj")
    return right, left, right_uv, left_uv


# ---------------------------------------------------------------------------
# L0: static checks
# ---------------------------------------------------------------------------


def test_rotate_map_targets_cover_every_consumer_and_producer(adapter):
    pre_run, (global_pair, uv_pair) = adapter.get_rotate_map(32)
    cfg = adapter.config.text_config
    right, left, right_uv, left_uv = _expected_maps(cfg, SPARSE_FREQ)

    assert set(pre_run[0].right_rot) == {"model.language_model.embed_tokens"}
    assert set(pre_run[0].left_rot) == {"model.multi_modal_projector.merge_linear_2"}
    assert set(global_pair.right_rot) == right
    assert set(global_pair.left_rot) == left
    assert set(uv_pair.right_rot) == right_uv
    assert set(uv_pair.left_rot) == left_uv


def test_rotate_map_excludes_indexer_when_layer_is_not_sparse(tmp_path):
    sparse = [0, 0, 1, 1, 1]
    _write_sparse_config(tmp_path, sparse)
    adapter = _make_adapter(tmp_path, _small_text_config())

    pre_run, (global_pair, uv_pair) = adapter.get_rotate_map(32)
    right, left, right_uv, left_uv = _expected_maps(adapter.config.text_config, sparse)

    assert set(global_pair.right_rot) == right
    assert set(global_pair.left_rot) == left
    assert "model.language_model.layers.0.self_attn.indexer.q_proj" not in global_pair.right_rot
    assert "model.language_model.layers.2.self_attn.indexer.q_proj" in global_pair.right_rot
    assert set(uv_pair.right_rot) == right_uv
    assert set(uv_pair.left_rot) == left_uv


def test_rotation_matrices_are_orthogonal_block_diagonal(adapter):
    pre_run, (global_pair, uv_pair) = adapter.get_rotate_map(32)
    rot = global_pair.right_rot["lm_head"].detach().cpu().float()
    rot_uv = uv_pair.right_rot[f"{LAYER.format(0)}.self_attn.o_proj"].detach().cpu().float()
    rot_embed = pre_run[0].right_rot["model.language_model.embed_tokens"].detach().cpu().float()

    assert rot.shape == (HIDDEN, HIDDEN)
    assert rot_uv.shape == (HEAD_DIM, HEAD_DIM)
    assert torch.equal(rot, rot_embed)

    block = rot[:32, :32]
    assert torch.allclose(block @ block.T, torch.eye(32), atol=1e-5)
    # Strictly block diagonal: no leakage across 32-wide blocks.
    assert rot[:32, 32:64].abs().max().item() == 0.0
    assert rot_uv[:32, 32:].abs().max().item() == 0.0


def test_rotate_map_rejects_block_size_not_dividing_dim(tmp_path):
    _write_sparse_config(tmp_path)
    adapter = _make_adapter(tmp_path, _small_text_config(head_dim=48))

    with pytest.raises(UnsupportedError):
        adapter.get_rotate_map(32)


def test_ln_fuse_map_matches_rotate_targets(adapter):
    pre_fused, fused = adapter.get_ln_fuse_map()
    cfg = adapter.config.text_config

    assert pre_fused == {"model.language_model.norm": ["lm_head"]}
    for layer_idx in range(cfg.num_hidden_layers):
        layer = LAYER.format(layer_idx)
        attn = fused[f"{layer}.input_layernorm"]
        assert attn[:3] == [
            f"{layer}.self_attn.q_proj",
            f"{layer}.self_attn.k_proj",
            f"{layer}.self_attn.v_proj",
        ]
        if SPARSE_FREQ[layer_idx]:
            assert f"{layer}.self_attn.indexer.q_proj" in attn
            assert f"{layer}.self_attn.indexer.k_proj" in attn

        post = fused[f"{layer}.post_attention_layernorm"]
        if cfg.moe_layer_freq[layer_idx]:
            assert f"{layer}.mlp.gate" in post
            assert f"{layer}.mlp.shared_experts.gate_proj" in post
            assert f"{layer}.mlp.shared_experts.up_proj" in post
            assert f"{layer}.mlp.experts.0.gate_proj" in post
            assert f"{layer}.mlp.experts.{NUM_EXPERTS - 1}.up_proj" in post
        else:
            assert post == [f"{layer}.mlp.gate_proj", f"{layer}.mlp.up_proj"]


def test_bake_names_is_empty(adapter):
    assert adapter.get_bake_names() == ([], [])


def test_rotate_map_enumerates_only_local_experts_under_ep(adapter):
    def fake_range(num_experts, rank, per_rank):
        start = rank * per_rank
        return 2, rank, start, start + per_rank

    per_rank = NUM_EXPERTS // 2
    rank_maps = []
    for rank in range(2):
        with patch.object(target, "resolve_expert_ep_range", lambda n, r=rank: fake_range(n, r, per_rank)):
            _, (global_pair, _) = adapter.get_rotate_map(32)
            _, fused = adapter.get_ln_fuse_map()
        rank_maps.append((global_pair, fused))

    prefix = f"{LAYER.format(3)}.mlp.experts."
    seen_right, seen_left = set(), set()
    for rank, (global_pair, fused) in enumerate(rank_maps):
        start = rank * per_rank
        expected = {f"{prefix}{i}.{proj}" for i in range(start, start + per_rank) for proj in ("gate_proj", "up_proj")}
        actual = {k for k in global_pair.right_rot if k.startswith(prefix)}
        assert actual == expected
        expected_fuse = {
            f"{prefix}{i}.{proj}" for i in range(start, start + per_rank) for proj in ("gate_proj", "up_proj")
        }
        expert_fuse = {t for t in fused[f"{LAYER.format(3)}.post_attention_layernorm"] if t.startswith(prefix)}
        assert expert_fuse == expected_fuse
        seen_right |= actual
        seen_left |= {k for k in global_pair.left_rot if k.startswith(prefix)}

    # Disjoint per rank and the union covers every routed expert.
    assert len(seen_right) == NUM_EXPERTS * 2  # gate_proj + up_proj
    assert len(seen_left) == NUM_EXPERTS  # down_proj


def test_convert_final_norm_turns_weight_plus_one_into_standard_rmsnorm():
    from torch import nn

    class _FakeGemmaNorm(nn.Module):
        def __init__(self, dim, eps):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(dim))
            self.eps = eps

    language_model = SimpleNamespace(norm=_FakeGemmaNorm(8, 1e-6))
    model = SimpleNamespace(model=SimpleNamespace(language_model=language_model))

    with patch.object(target, "MiniMaxM3VLRMSNorm", _FakeGemmaNorm):
        MiniMaxM3ModelAdapter._convert_final_norm(model)

    converted = language_model.norm
    assert isinstance(converted, _StandardRMSNorm)
    assert torch.allclose(converted.weight, torch.ones(8))


# ---------------------------------------------------------------------------
# L1: algebraic identity on the real 5-layer reduced checkpoint
# ---------------------------------------------------------------------------


pytestmark_tiny5 = pytest.mark.skipif(
    not HAS_TINY5, reason=f"MiniMax-M3.1 5-layer checkpoint not found at {TINY5_MODEL}"
)


def _ckpt_key(module_target: str, moe_layer: bool = False) -> str:
    if module_target == "lm_head":
        return "language_model.lm_head.weight"
    if not module_target.startswith("model.language_model."):
        raise AssertionError(f"unexpected rotation target {module_target}")
    # The checkpoint keeps the indexer flat: self_attn.index_q_proj.
    if ".self_attn.indexer." in module_target:
        head, tail = module_target.split(".self_attn.indexer.", 1)
        module_target = f"{head}.self_attn.index_{tail}"
    if moe_layer and ".mlp." in module_target:
        head, rest = module_target.split(".mlp.", 1)
        parts = rest.split(".")
        if parts[0] == "experts":
            parts[2] = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}[parts[2]]
            rest = ".".join(parts)
        module_target = f"{head}.block_sparse_moe.{rest}"
    return "language_model.model." + module_target[len("model.language_model.") :] + ".weight"


def _is_moe_target(adapter, module_target: str) -> bool:
    layer_idx = int(module_target.split(".layers.", 1)[1].split(".", 1)[0])
    return adapter._is_moe_layer(layer_idx)


def _load_slice(weight_map, key, rows=slice(None), cols=slice(None)) -> torch.Tensor:
    shard = weight_map[key]
    with safe_open(str(TINY5_MODEL / shard), framework="pt", device="cpu") as handle:
        return handle.get_slice(key)[rows, cols].to(torch.float32)


def _block(rot: torch.Tensor, index: int) -> torch.Tensor:
    return rot[index * 32 : (index + 1) * 32, index * 32 : (index + 1) * 32]


def _assert_right_rotation(weight_map, module_target, rot, block_index=0, moe_layer=False):
    weight = _load_slice(
        weight_map,
        _ckpt_key(module_target, moe_layer=moe_layer),
        slice(None),
        slice(block_index * 32, (block_index + 1) * 32),
    )
    rot_block = _block(rot, block_index)
    x = torch.randn(2, 32, generator=torch.Generator().manual_seed(0))

    rotated_weight = weight @ rot_block
    torch.testing.assert_close((x @ rot_block) @ rotated_weight.T, x @ weight.T, rtol=1e-3, atol=1e-4)


def _assert_left_rotation(weight_map, module_target, rot, block_index=0, moe_layer=False):
    weight = _load_slice(
        weight_map,
        _ckpt_key(module_target, moe_layer=moe_layer),
        slice(block_index * 32, (block_index + 1) * 32),
        slice(None),
    )
    rot_block = _block(rot, block_index)
    x = torch.randn(2, weight.shape[1], generator=torch.Generator().manual_seed(1))

    rotated_weight = rot_block.T @ weight
    torch.testing.assert_close(x @ rotated_weight.T, (x @ weight.T) @ rot_block, rtol=1e-3, atol=1e-4)


@pytest.fixture(scope="module")
def tiny5():
    if not HAS_TINY5:
        pytest.skip("5-layer checkpoint not available")
    config = json.loads((TINY5_MODEL / "config.json").read_text(encoding="utf-8"))
    adapter = _make_adapter(TINY5_MODEL, _ns(config["text_config"]))
    weight_map = json.loads((TINY5_MODEL / "quant_model_weights.safetensors.index.json").read_text(encoding="utf-8"))[
        "weight_map"
    ]
    _, (global_pair, uv_pair) = adapter.get_rotate_map(32)
    rot = global_pair.right_rot["lm_head"].detach().cpu().float()
    rot_uv = uv_pair.right_rot[f"{LAYER.format(0)}.self_attn.o_proj"].detach().cpu().float()
    return SimpleNamespace(
        adapter=adapter,
        weight_map=weight_map,
        rot=rot,
        rot_uv=rot_uv,
        global_pair=global_pair,
        uv_pair=uv_pair,
    )


@pytestmark_tiny5
@pytest.mark.parametrize(
    "module_target",
    [
        "{layer0}.self_attn.q_proj",
        "{layer0}.self_attn.k_proj",
        "{layer0}.self_attn.v_proj",
        "{layer0}.self_attn.indexer.q_proj",
        "{layer0}.self_attn.indexer.k_proj",
        "{layer0}.mlp.gate_proj",
        "{layer0}.mlp.up_proj",
        "{layer3}.mlp.gate",
        "{layer3}.mlp.shared_experts.gate_proj",
        "{layer3}.mlp.shared_experts.up_proj",
        "{layer3}.mlp.experts.0.gate_proj",
        "{layer3}.mlp.experts.0.up_proj",
    ],
)
def test_right_rotation_preserves_linear_tiny5(tiny5, module_target):
    module_target = module_target.format(layer0=LAYER.format(0), layer3=LAYER.format(3))
    assert module_target in tiny5.global_pair.right_rot
    _assert_right_rotation(
        tiny5.weight_map,
        module_target,
        tiny5.rot,
        moe_layer=_is_moe_target(tiny5.adapter, module_target),
    )


@pytestmark_tiny5
@pytest.mark.parametrize(
    "module_target",
    [
        "{layer0}.self_attn.o_proj",
        "{layer0}.mlp.down_proj",
        "{layer3}.mlp.shared_experts.down_proj",
        "{layer3}.mlp.experts.0.down_proj",
    ],
)
def test_left_rotation_preserves_linear_tiny5(tiny5, module_target):
    module_target = module_target.format(layer0=LAYER.format(0), layer3=LAYER.format(3))
    assert module_target in tiny5.global_pair.left_rot
    _assert_left_rotation(
        tiny5.weight_map,
        module_target,
        tiny5.rot,
        moe_layer=_is_moe_target(tiny5.adapter, module_target),
    )


@pytestmark_tiny5
def test_v_o_head_dim_rotation_pair_tiny5(tiny5):
    layer = LAYER.format(0)
    # v_proj: 4 KV heads x head_dim output blocks; pick the first 32-wide block.
    v_weight = _load_slice(tiny5.weight_map, _ckpt_key(f"{layer}.self_attn.v_proj"), slice(0, 32), slice(None))
    o_weight = _load_slice(tiny5.weight_map, _ckpt_key(f"{layer}.self_attn.o_proj"), slice(None), slice(0, 32))

    row_rot = _block(tiny5.rot_uv, 0)
    x = torch.randn(2, v_weight.shape[1], generator=torch.Generator().manual_seed(2))
    v = x @ v_weight.T
    v_rotated = v @ row_rot

    # o_proj right rotation uses the same 32-wide block on its input.
    o_rotated = v_rotated @ (o_weight @ row_rot).T
    torch.testing.assert_close(o_rotated, v @ o_weight.T, rtol=1e-3, atol=1e-4)


@pytestmark_tiny5
def test_gemma_norm_plus_one_converts_to_standard_rmsnorm(tiny5):
    layer = LAYER.format(0)
    key = _ckpt_key(f"{layer}.input_layernorm")
    with safe_open(str(TINY5_MODEL / tiny5.weight_map[key]), framework="pt", device="cpu") as handle:
        weight = handle.get_slice(key)[:].to(torch.float32)

    hidden = weight.shape[0]
    standard = _StandardRMSNorm(hidden, 1e-6)
    standard.weight.data = weight + 1

    x = torch.randn(2, hidden, generator=torch.Generator().manual_seed(3))
    # Gemma-style runtime: normalize(x) * (1 + weight).
    expected = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + weight)
    torch.testing.assert_close(standard(x), expected, rtol=1e-4, atol=1e-5)
