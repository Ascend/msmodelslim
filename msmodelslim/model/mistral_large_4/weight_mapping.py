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

Mistral-Large-4 权重映射层。

背景：官方 checkpoint 使用 Mistral 原生扁平命名，与 transformers 的模块命名不一致，
且 MoE 专家的存储形态不同，因此不能直接 ``load_state_dict(检查点 key)``。

| 检查点 key                                   | transformers 模块参数                     |
| -------------------------------------------- | ----------------------------------------- |
| ``layers.N.attention.wq.weight``             | ``self_attn.q_proj.weight``               |
| ``layers.N.attention.wo.weight``             | ``self_attn.o_proj.weight``               |
| ``layers.N.attention.wkv_a_with_mqa.weight`` | ``self_attn.kv_a_proj_with_mqa.weight``  |
| ``layers.N.attention.kv_a_norm.weight``     | ``self_attn.kv_a_layernorm.weight``      |
| ``layers.N.attention.wkv_b.weight``          | ``self_attn.kv_b_proj.weight``           |
| ``layers.N.attention_norm.weight``           | ``input_layernorm.weight``               |
| ``layers.N.ffn_norm.weight``                 | ``post_attention_layernorm.weight``      |
| ``layers.N.gate.weight``                     | ``mlp.gate.weight``                      |
| ``layers.N.attention.indexer.wq_b.weight``   | ``self_attn.indexer.wq_b.weight``         |
| ``layers.N.feed_forward.w1/w3/w2.weight``    | ``mlp.gate_proj/up_proj/down_proj``       |
| ``layers.N.shared_experts.w1/w3/w2``         | ``mlp.shared_experts.{gate,up,down}_proj``|
| ``layers.N.experts.{e}.w1/w3/w2.weight``    | ``mlp.experts.{e}.gate/up/down_proj``     |

两个关键点：

1. **映射器只读原始张量**：专家按 ``w1/w3/w2`` 逐项读取，FP8 权重保持原始 dtype；
   加载完成后再由公共 ``auto_convert_module_fp8_to_bf16`` 入口统一反量化；
2. **Mistral 原生 FP8 标度固定为 128x128 block**：索引中的 block scale
   使用 ``.qscale_weight`` 后缀。

顶层视觉与投影 key（vision_encoder / vision_language_adapter / pre_mm_projector_norm）
也按官方索引做了显式映射。
"""

import re
from typing import Any, Dict, Iterable, Tuple

import torch
from safetensors import safe_open

from msmodelslim.utils.exception import InvalidModelError
from msmodelslim.utils.security import MAX_READ_FILE_SIZE_32G, get_valid_read_path

_UNSTACKED_EXPERT_RE = re.compile(r"^mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)$")
_UNSTACKED_EXPERT_PROJECTION = {
    "gate_proj": "w1",
    "up_proj": "w3",
    "down_proj": "w2",
}

# decoder 参数的后缀不是统一的 .weight/.bias，需要按完整名称显式映射。
_DECODER_FULL_NAME_MAP: Dict[str, str] = {
    "self_attn.softmax_scaling.scale": "attention.ssmax_scaling.s",
    "self_attn.softmax_scaling.bias": "attention.ssmax_scaling.b",
    "self_attn.indexer.softmax_scaling.scale": "attention.indexer.ssmax_scaling.s",
    "self_attn.indexer.softmax_scaling.bias": "attention.indexer.ssmax_scaling.b",
}

_TOPLEVEL_FULL_NAME_MAP: Dict[str, str] = {
    "model.language_model.rotary_emb.alpha": "lerope.alpha",
}

# HF 参数名 -> 检查点 stem（不含前缀、不含 .weight）
_DECODER_DIRECT_NAME_MAP: Dict[str, str] = {
    # attention
    "self_attn.q_proj": "attention.wq",
    "self_attn.o_proj": "attention.wo",
    "self_attn.kv_a_proj_with_mqa": "attention.wkv_a_with_mqa",
    "self_attn.kv_a_layernorm": "attention.kv_a_norm",
    "self_attn.kv_b_proj": "attention.wkv_b",
    # indexer
    "self_attn.indexer.q_input_norm": "attention.indexer.q_input_norm",
    "self_attn.indexer.wq_b": "attention.indexer.wq_b",
    "self_attn.indexer.wk": "attention.indexer.wk",
    "self_attn.indexer.k_norm": "attention.indexer.k_norm",
    "self_attn.indexer.weights_proj": "attention.indexer.weights_proj",
    # norms
    "input_layernorm": "attention_norm",
    "post_attention_layernorm": "ffn_norm",
    # router
    "mlp.gate": "gate",
    # dense FFN（第 0 层）
    "mlp.gate_proj": "feed_forward.w1",
    "mlp.up_proj": "feed_forward.w3",
    "mlp.down_proj": "feed_forward.w2",
    # shared expert
    "mlp.shared_experts.gate_proj": "shared_experts.w1",
    "mlp.shared_experts.up_proj": "shared_experts.w3",
    "mlp.shared_experts.down_proj": "shared_experts.w2",
}

# 顶层（非 decoder 层）参数 -> 检查点 stem
_TOPLEVEL_NAME_MAP: Dict[str, str] = {
    "model.language_model.embed_tokens": "tok_embeddings",
    "model.language_model.norm": "norm",
    "lm_head": "output",
    "model.multi_modal_projector.norm": "pre_mm_projector_norm",
    "model.multi_modal_projector.patch_merger.merging_layer": "patch_merger.merging_layer",
    "model.multi_modal_projector.linear_1": "vision_language_adapter.w_in",
    "model.multi_modal_projector.linear_2": "vision_language_adapter.w_out",
}

_VISION_TOWER_PREFIX = "model.vision_tower."
_DSPARK_PREFIX = "mtp_dspark."
_VISION_TOWER_NAME_MAP = {
    ".attention.q_proj": ".attention.wq",
    ".attention.k_proj": ".attention.wk",
    ".attention.v_proj": ".attention.wv",
    ".attention.o_proj": ".attention.wo",
    ".feed_forward.gate_proj": ".feed_forward.w1",
    ".feed_forward.up_proj": ".feed_forward.w3",
    ".feed_forward.down_proj": ".feed_forward.w2",
}

_LAYER_MODEL_NAME_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")


def _vision_checkpoint_stem(stem: str) -> str:
    """Map a Transformers vision stem to the original FP8 checkpoint namespace."""
    stripped = stem[len(_VISION_TOWER_PREFIX) :]
    for model_suffix, checkpoint_suffix in _VISION_TOWER_NAME_MAP.items():
        if stripped.endswith(model_suffix):
            return "vision_encoder." + stripped[: -len(model_suffix)] + checkpoint_suffix
    return "vision_encoder." + stripped


def _vision_description_stem(stem: str) -> str:
    """Map a Transformers vision stem to the AscendV1 export description.

    The original checkpoint renames vision projections to ``wq/wk/wv/wo``, but
    the current AscendV1 exporter keeps the Transformers ``*_proj`` names.
    """
    return "vision_encoder." + stem[len(_VISION_TOWER_PREFIX) :]


def _decoder_description_rest(rest: str) -> str:
    special = _DECODER_FULL_NAME_MAP.get(rest)
    if special is not None:
        return special

    expert = re.match(r"^mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)(?=\.|$)", rest)
    if expert is not None:
        expert_idx, projection = expert.groups()
        replacement = f"experts.{int(expert_idx)}.{_UNSTACKED_EXPERT_PROJECTION[projection]}"
        return replacement + rest[expert.end() :]

    stem, suffix = _strip_suffix(rest)
    direct = _DECODER_DIRECT_NAME_MAP.get(stem, stem)
    return direct + suffix


def model_name_to_description_name(model_name: str) -> str:
    """Map a Transformers module/state name to an AscendV1 description name.

    Mistral-Large-4 exports use the native checkpoint namespace, while the
    inference shell exposes the Transformers module namespace. This resolver is
    used by the generic AscendV1 loader so quantization descriptions can be
    matched without duplicating model-specific naming rules in the format layer.
    """
    if not model_name:
        return model_name

    special = _DECODER_FULL_NAME_MAP.get(model_name)
    if special is None:
        special = _TOPLEVEL_FULL_NAME_MAP.get(model_name)
    if special is not None:
        return special

    layer_match = _LAYER_MODEL_NAME_RE.match(model_name)
    if layer_match is not None:
        layer_idx, rest = layer_match.groups()
        return f"layers.{layer_idx}.{_decoder_description_rest(rest)}"

    stem, suffix = _strip_suffix(model_name)
    if stem.startswith(_VISION_TOWER_PREFIX):
        return _vision_description_stem(stem) + suffix

    top_level = _TOPLEVEL_NAME_MAP.get(stem, stem)
    return top_level + suffix


def _strip_suffix(name: str) -> Tuple[str, str]:
    """把参数名拆成 (stem, suffix)，后缀保留 ``.weight`` 或 ``.bias``。"""
    for suffix in (".weight", ".bias"):
        if name.endswith(suffix):
            return name[: -len(suffix)], suffix
    return name, ""


def checkpoint_name(
    param_name: str,
    ckpt_prefix: str = "",
    *,
    top_level: bool = False,
) -> str:
    """Resolve the single native Mistral checkpoint key for an HF parameter.

    The adapter and the post-load FP8 converter share this resolver so expert
    flattening, Mistral's native attention names and top-level vision aliases
    cannot drift apart.
    """
    checkpoint_key = _DECODER_FULL_NAME_MAP.get(param_name)
    if checkpoint_key is None:
        checkpoint_key = _TOPLEVEL_FULL_NAME_MAP.get(param_name)
    if checkpoint_key is not None:
        return f"{ckpt_prefix}.{checkpoint_key}" if ckpt_prefix else checkpoint_key

    stem, suffix = _strip_suffix(param_name)
    unstacked_expert = _UNSTACKED_EXPERT_RE.match(stem)
    if unstacked_expert is not None:
        expert_idx, projection = unstacked_expert.groups()
        mapped = f"experts.{int(expert_idx)}.{_UNSTACKED_EXPERT_PROJECTION[projection]}"
        return f"{ckpt_prefix}.{mapped}{suffix}" if ckpt_prefix else f"{mapped}{suffix}"

    if top_level and stem.startswith(_VISION_TOWER_PREFIX):
        mapped = _vision_checkpoint_stem(stem)
    elif top_level and stem.startswith(_DSPARK_PREFIX):
        # DSpark is export-only in Transformers, so its parameter names already
        # match the native checkpoint namespace.
        mapped = stem
    else:
        source_map = _TOPLEVEL_NAME_MAP if top_level else _DECODER_DIRECT_NAME_MAP
        mapped = source_map.get(stem)
        if mapped is None:
            raise InvalidModelError(
                f"Unsupported Mistral-Large-4 parameter name '{param_name}'",
                action="Use the official MistralLarge4ForConditionalGeneration checkpoint layout",
            )

    return f"{ckpt_prefix}.{mapped}{suffix}" if ckpt_prefix else f"{mapped}{suffix}"


class MistralLarge4WeightMapper:
    """把检查点 key 解析成 HF 参数名，并读取原始权重张量。"""

    def __init__(self, model_path: str, weight_map: Dict[str, str]):
        self.model_path = model_path
        self.weight_map = weight_map

    # -- 基础 ---------------------------------------------------------- #
    def _read(self, handle_cache: Dict[str, Any], key: str, device: str = "cpu") -> torch.Tensor:
        file_name = self.weight_map[key]
        handle = handle_cache.get(file_name)
        if handle is None:
            file_path = get_valid_read_path(
                f"{self.model_path}/{file_name}", extensions="safetensors", size_max=MAX_READ_FILE_SIZE_32G
            )
            handle = safe_open(file_path, framework="pt", device=device)
            handle_cache[file_name] = handle
        return handle.get_tensor(key)

    # -- decoder 层 ---------------------------------------------------- #
    def layer_state_dict(
        self,
        idx: int,
        ckpt_prefix: str,
        param_names: Iterable[str],
    ) -> Dict[str, torch.Tensor]:
        """构造第 ``idx`` 层的 state_dict，值为 checkpoint 中的原始 dtype。"""
        state: Dict[str, torch.Tensor] = {}
        handles: Dict[str, Any] = {}

        for param_name in param_names:
            key = checkpoint_name(param_name, ckpt_prefix)
            if key not in self.weight_map:
                raise InvalidModelError(
                    f"Missing Mistral-Large-4 weight '{param_name}' for layer {idx} (expected checkpoint key '{key}')",
                    action="Please check the official Mistral-Large-4 safetensors index",
                )

            state[param_name] = self._read(handles, key)

        return state

    # -- 顶层 ---------------------------------------------------------- #
    def toplevel_state_dict(self, param_names: Iterable[str]) -> Dict[str, torch.Tensor]:
        """embedding / final norm / lm_head / 视觉塔 / projector 等非层原始参数。"""
        state: Dict[str, torch.Tensor] = {}
        handles: Dict[str, Any] = {}

        for param_name in param_names:
            key = checkpoint_name(param_name, top_level=True)
            if key not in self.weight_map:
                raise InvalidModelError(
                    f"Missing Mistral-Large-4 top-level weight '{param_name}' (expected checkpoint key '{key}')",
                    action="Please check the official Mistral-Large-4 safetensors index",
                )
            state[param_name] = self._read(handles, key)

        return state
