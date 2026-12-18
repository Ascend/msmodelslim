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
# pylint: disable=too-many-lines

import gc
import os
import re
from collections import defaultdict
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple, Union
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.nn.functional as F
import transformers
from packaging.version import Version
from safetensors import safe_open
from torch import nn
from tqdm import tqdm
from transformers import AutoTokenizer
from transformers.models.minimax_m3_vl import modeling_minimax_m3_vl as m3_modeling
from transformers.models.minimax_m3_vl.modeling_minimax_m3_vl import (
    MiniMaxM3VLDecoderLayer,
    MiniMaxM3VLDenseMLP,
    MiniMaxM3VLRMSNorm,
    MiniMaxM3VLSparseMoeBlock,
)


from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.const import DeviceType
from msmodelslim.core.graph import AdapterConfig, MappingConfig
from msmodelslim.model.common.layer_wise_forward import (
    generated_decoder_layer_visit_func,
)
from msmodelslim.model.common.utils import resolve_expert_ep_range
from msmodelslim.model.common.vlm_base import VLMBaseModelAdapter
from msmodelslim.model.interface_hub import (
    AscendV1GlobalModelDtypeInterface,
    AscendV1SaveInterface,
    AttentionAnalysisInterface,
    FA3QuantAdapterInterface,
    FA3QuantPlaceHolder,
    FlexSmoothQuantInterface,
    IterSmoothInterface,
    LayerWiseOffloadOptionalInterface,
    ModelInfoInterface,
    ModelSlimPipelineInterfaceV1,
    QuaRotInterface,
)
from msmodelslim.utils.exception import InvalidModelError, UnsupportedError
from msmodelslim.utils.logging import get_logger, logger_setter
from msmodelslim.utils.security import (
    MAX_READ_FILE_SIZE_32G,
    get_valid_read_path,
    json_safe_load,
    json_safe_dump,
)

from .convert import nvfp4_ct
from .dspark_export import export_dspark
from .moe_utils import UnstackedM3MoeBlock, UnstackedM3DenseMLP


class _StandardRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


HF_INDEX_NAME = "model.safetensors.index.json"
ASCENDV1_INDEX_NAME = "quant_model_weights.safetensors.index.json"
ASCENDV1_SINGLE_NAME = "quant_model_weights.safetensors"
ASCENDV1_DESC_NAME = "quant_model_description.json"
TEXT_LAYER_PREFIX = "model.language_model.layers."
_ASCENDV1_META_KEYS = frozenset({"version", "model_quant_type", "group_size", "metadata", "optional"})
MX_SCALE_INV_SUFFIX = ".weight_scale_inv"
MX_SCALE_SUFFIX = ".weight_scale"
MX_SCALE_SUFFIXES = (MX_SCALE_INV_SUFFIX, MX_SCALE_SUFFIX)
MX_BLOCK_SIZE = 32
NVFP4_PACKED_SUFFIX = ".weight_packed"
NVFP4_SCALE_SUFFIX = ".weight_scale"
NVFP4_GLOBAL_SCALE_SUFFIX = ".weight_global_scale"
NVFP4_INPUT_GLOBAL_SCALE_SUFFIX = ".input_global_scale"
_CKPT_LAYER_PREFIX = "language_model.model.layers."
_F8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
_INDEXER_PER_HEAD_BLOCK_MASK_MIN_TRANSFORMERS = Version("5.13.0")


def _uses_per_head_indexer_block_mask() -> bool:
    return Version(transformers.__version__) >= _INDEXER_PER_HEAD_BLOCK_MASK_MIN_TRANSFORMERS


class _EmptyM3Experts(nn.Module):
    """EP-only placeholder for ``MiniMaxM3VLExperts``.

    The transformers ``MiniMaxM3VLExperts`` allocates two full-size 3D
    parameters (``gate_up_proj`` / ``down_proj``) covering *all* routed
    experts in ``__init__``. Under expert parallelism the decoder layer is
    patched to use this placeholder during construction, and the MoE block is
    immediately replaced by an EP-sharded ``UnstackedM3MoeBlock`` so that no
    rank ever materializes the non-local expert weights.
    """

    def __init__(self, config=None):
        super().__init__()


def _device_name(device: DeviceType) -> str:
    return "npu" if device == DeviceType.NPU else "cpu"


def _f8_to_float32(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dtype in _F8_DTYPES:
        # Ascend NPU has an in-place F8->F32 cast bug; route the cast via CPU.
        return tensor.cpu().to(torch.float32)
    return tensor.to(torch.float32)


def _dequant_mxfp8_weight(
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    block_size: int = MX_BLOCK_SIZE,
) -> torch.Tensor:
    """Dequantize MXFP8 (E4M3 weight + E8M0 scale per 1x32 block) to float32."""
    if weight.ndim != 2:
        raise InvalidModelError(f"MXFP8 weight must be 2D, got {tuple(weight.shape)}.")
    out_features, in_features = weight.shape
    if in_features % block_size:
        raise InvalidModelError(f"MXFP8 weight in_features={in_features} is not divisible by block_size={block_size}.")
    blocks = in_features // block_size
    if tuple(weight_scale_inv.shape) != (out_features, blocks):
        raise InvalidModelError(
            f"MXFP8 weight_scale_inv shape {tuple(weight_scale_inv.shape)} != {(out_features, blocks)}."
        )
    if weight_scale_inv.dtype is not torch.uint8:
        raise InvalidModelError(f"MXFP8 weight_scale_inv must be uint8 (E8M0), got {weight_scale_inv.dtype}.")
    exponent = weight_scale_inv.to(torch.int16).to(torch.float32) - 127.0
    reshaped = _f8_to_float32(weight).reshape(out_features, blocks, block_size)
    return (reshaped * torch.exp2(exponent).unsqueeze(-1)).reshape(out_features, in_features)


@logger_setter()
class MiniMaxM3ModelAdapter(  # pylint: disable=too-many-ancestors
    VLMBaseModelAdapter,
    ModelInfoInterface,
    ModelSlimPipelineInterfaceV1,
    IterSmoothInterface,
    FlexSmoothQuantInterface,
    QuaRotInterface,
    LayerWiseOffloadOptionalInterface,
    AscendV1SaveInterface,
    AscendV1GlobalModelDtypeInterface,
    FA3QuantAdapterInterface,
    AttentionAnalysisInterface,
):
    def __init__(self, model_type: str, model_path: Path, trust_remote_code: bool = False):
        self._tokenizer = None
        self._ascendv1_float_input_cache = False
        super().__init__(model_type, model_path, trust_remote_code)
        if getattr(self.config, "model_type", None) != "minimax_m3_vl":
            raise InvalidModelError(
                f"MiniMaxM3ModelAdapter expects model_type minimax_m3_vl, got {getattr(self.config, 'model_type', None)}",
                action="Please check the model path or use another adapter.",
            )

    @staticmethod
    def _trim_off_by_one_layer_lists(raw: Dict) -> bool:
        """Trim per-layer lists that are one longer than ``num_hidden_layers``.

        The released MiniMax-M3.1 config carries 61 entries in
        ``sparse_attention_freq``/``moe_layer_freq`` for a 60-layer checkpoint,
        which transformers' strict config validation rejects.  Only exactly
        off-by-one lists are trimmed.
        """
        text = raw.get("text_config") or {}
        layers = text.get("num_hidden_layers") or raw.get("num_hidden_layers")
        if not isinstance(layers, int) or layers <= 0:
            return False
        trimmed = False

        def _trim(container: Dict) -> None:
            nonlocal trimmed
            for key in (
                "moe_layer_freq",
                "layer_types",
                "mlp_layer_types",
                "sparse_attention_freq",
                "sparse_disable_index_value",
            ):
                value = container.get(key)
                if isinstance(value, list) and len(value) == layers + 1:
                    container[key] = value[:layers]
                    trimmed = True

        _trim(text)
        _trim(text.get("sparse_attention_config") or {})
        return trimmed

    @staticmethod
    def _disable_hf_quantization_config(config):
        """Keep compressed-tensors weights under the adapter's own loader.

        Transformers 5.12 interprets ``quantization_config=mxfp8`` during
        ``from_pretrained`` and validates CUDA compute capability, which is not
        available on Ascend NPU.  The MiniMax adapter performs NVFP4/MXFP8
        dequantization itself during layer loading, so HF auto-quantization must
        be disabled before constructing the model.
        """
        for container in (
            config,
            getattr(config, "text_config", None),
            getattr(config, "vision_config", None),
        ):
            if container is not None and hasattr(container, "quantization_config"):
                delattr(container, "quantization_config")
        return config

    def _load_config(self, trust_remote_code: bool = False):
        model_path = os.fspath(self.model_path)
        config_path = os.path.join(model_path, "config.json")
        if not os.path.exists(config_path):
            return self._disable_hf_quantization_config(super()._load_config(trust_remote_code=trust_remote_code))
        raw = json_safe_load(config_path)
        raw.pop("quantization_config", None)
        raw_text = raw.get("text_config")
        if isinstance(raw_text, dict):
            raw_text.pop("quantization_config", None)
        if not self._trim_off_by_one_layer_lists(raw):
            return self._disable_hf_quantization_config(super()._load_config(trust_remote_code=trust_remote_code))
        from transformers.models.minimax_m3_vl.configuration_minimax_m3_vl import (
            MiniMaxM3VLConfig,
        )

        text = raw.get("text_config") or {}
        get_logger().info(
            "Trimmed off-by-one per-layer config lists to num_hidden_layers=%s",
            text.get("num_hidden_layers") or raw.get("num_hidden_layers"),
        )
        return self._disable_hf_quantization_config(MiniMaxM3VLConfig.from_dict(raw))

    def get_model_pedigree(self) -> str:
        return "minimax_m3"

    def get_model_type(self) -> str:
        return self.model_type

    def get_layer_wise_offload_device(self):
        return "meta"

    @lru_cache(maxsize=1)
    def _get_weight_map(self) -> Dict[str, str]:
        model_path = os.fspath(self.model_path)
        index_path = os.path.join(model_path, HF_INDEX_NAME)
        if os.path.exists(index_path):
            return json_safe_load(index_path)["weight_map"]

        # AscendV1 FLOAT checkpoints can be used directly as the PTQ input.
        ascendv1_index = os.path.join(model_path, ASCENDV1_INDEX_NAME)
        if os.path.exists(ascendv1_index):
            return json_safe_load(ascendv1_index)["weight_map"]

        single_file = os.path.join(model_path, ASCENDV1_SINGLE_NAME)
        if os.path.exists(single_file):
            single_file = get_valid_read_path(single_file, extensions="safetensors", size_max=MAX_READ_FILE_SIZE_32G)
            with safe_open(single_file, framework="pt", device="cpu") as handle:
                return {key: ASCENDV1_SINGLE_NAME for key in handle.keys()}

        raise InvalidModelError(
            f"No {HF_INDEX_NAME} or {ASCENDV1_INDEX_NAME} found under {model_path}.",
            action="Please provide HuggingFace weights or an AscendV1 FLOAT export.",
        )

    def _is_ascendv1_float_input(self) -> bool:
        """True when ``model_path`` is an AscendV1 export used as PTQ input.

        FLOAT tensors are loaded as-is; ``W8A8_MXFP8`` layers (``.weight`` F8 +
        ``.weight_scale`` E8M0) are dequantized on load by
        ``_dequantize_mxfp8_weights``.
        """
        cached = getattr(self, "_ascendv1_float_input_cache", None)
        if cached is not None:
            return cached

        model_path = os.fspath(self.model_path)
        has_ascendv1 = os.path.exists(os.path.join(model_path, ASCENDV1_INDEX_NAME)) or os.path.exists(
            os.path.join(model_path, ASCENDV1_SINGLE_NAME)
        )
        is_ascendv1 = has_ascendv1 and not os.path.exists(os.path.join(model_path, HF_INDEX_NAME))

        if is_ascendv1:
            desc_path = os.path.join(model_path, ASCENDV1_DESC_NAME)
            if not os.path.exists(desc_path):
                raise InvalidModelError(
                    f"AscendV1 checkpoint at {model_path} is missing {ASCENDV1_DESC_NAME}.",
                    action="Please provide a complete AscendV1 export or use the HuggingFace weights.",
                )
            description = json_safe_load(desc_path)
            allowed = {"FLOAT", "W8A8_MXFP8"}
            unsupported = [
                key
                for key, value in description.items()
                if isinstance(value, str) and key not in _ASCENDV1_META_KEYS and value not in allowed
            ]
            if unsupported:
                raise InvalidModelError(
                    "AscendV1 input supports only FLOAT and W8A8_MXFP8 entries, "
                    f"but found unsupported entries (e.g. {unsupported[:3]}).",
                    action="Please convert/dequantize the checkpoint to FLOAT or MXFP8 first.",
                )
            get_logger().info("Detected AscendV1 FLOAT/MXFP8 checkpoint at %s", model_path)

        self._ascendv1_float_input_cache = bool(is_ascendv1)
        return self._ascendv1_float_input_cache

    def _load_raw_weights_for_layer(
        self, idx: int, expert_range: Optional[Tuple[int, int]] = None
    ) -> Dict[str, torch.Tensor]:
        weight_map = self._get_weight_map()
        ckpt_prefix = f"language_model.model.layers.{idx}"
        # EP: never read non-local expert weights from the checkpoint.
        expert_start, expert_end = expert_range if expert_range is not None else (0, 0)
        file_groups = defaultdict(list)
        for ckpt_name, shard_file in weight_map.items():
            if not ckpt_name.startswith(ckpt_prefix + "."):
                continue
            if expert_range is not None:
                rel = ckpt_name[len(ckpt_prefix) + 1 :]
                expert_match = re.match(r"block_sparse_moe\.experts\.(\d+)\.", rel)
                if expert_match is not None and not expert_start <= int(expert_match.group(1)) < expert_end:
                    continue
            file_groups[shard_file].append(ckpt_name)
        if expert_range is not None:
            get_logger().debug(
                "[EP_CHECK] rank=%s layer=%s loading checkpoint experts=[%s,%s)",
                dist.get_rank() if dist.is_initialized() else 0,
                idx,
                expert_start,
                expert_end,
            )
        raw_weights = {}
        for file_name, ckpt_names in tqdm(file_groups.items(), desc=f"Loading layer {idx}", leave=False):
            file_path = os.path.join(self.model_path, file_name)
            file_path = get_valid_read_path(file_path, extensions="safetensors", size_max=MAX_READ_FILE_SIZE_32G)
            with safe_open(file_path, framework="pt", device="cpu") as f:
                for ckpt_name in ckpt_names:
                    raw_weights[ckpt_name] = f.get_tensor(ckpt_name)
        self._dequantize_loaded_weights(raw_weights)
        return raw_weights

    def _dequantize_loaded_weights(self, raw_weights: Dict[str, torch.Tensor]) -> None:
        """Dequantize encoded checkpoint groups before HF-name remapping.

        Native compressed-tensors checkpoints are converted one decoder layer at a
        time, so PTQ does not need a full BF16 intermediate checkpoint.  Plain
        BF16/FP16 checkpoints contain neither NVFP4 packed groups nor MXFP8 scale
        sidecars, so both conversion paths are no-ops for them.
        """
        dtype = self._dequantize_dtype()
        self._dequantize_nvfp4_weights(raw_weights, dtype)
        self._dequantize_mxfp8_weights(raw_weights, dtype)

    def _dequantize_dtype(self) -> torch.dtype:
        dtype = self.get_global_model_torch_dtype()
        if dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            return torch.bfloat16
        return dtype

    def _dequantize_nvfp4_weights(self, raw_weights: Dict[str, torch.Tensor], dtype: torch.dtype) -> None:
        """Dequantize CT NVFP4 packed linear groups and remove their sidecars."""
        packed_keys = sorted(key for key in raw_weights if key.endswith(NVFP4_PACKED_SUFFIX))
        for packed_key in packed_keys:
            base = packed_key[: -len(NVFP4_PACKED_SUFFIX)]
            scale_key = base + NVFP4_SCALE_SUFFIX
            global_scale_key = base + NVFP4_GLOBAL_SCALE_SUFFIX
            missing = [key for key in (scale_key, global_scale_key) if key not in raw_weights]
            if missing:
                raise InvalidModelError(
                    f"Incomplete NVFP4 tensor group for {packed_key}; missing {missing}.",
                    action="Please verify that the source checkpoint uses compressed-tensors NVFP4.",
                )
            raw_weights[base + ".weight"] = nvfp4_ct.weight_dequant(
                raw_weights[packed_key],
                raw_weights[scale_key],
                raw_weights[global_scale_key],
                group_size=16,
            ).to(dtype)
            del raw_weights[packed_key]
            del raw_weights[scale_key]
            del raw_weights[global_scale_key]
            raw_weights.pop(base + NVFP4_INPUT_GLOBAL_SCALE_SUFFIX, None)

        orphan_groups = [
            key
            for key in raw_weights
            if key.endswith(
                (
                    NVFP4_PACKED_SUFFIX,
                    NVFP4_GLOBAL_SCALE_SUFFIX,
                    NVFP4_INPUT_GLOBAL_SCALE_SUFFIX,
                )
            )
        ]
        if orphan_groups:
            raise InvalidModelError(
                f"Incomplete NVFP4 tensor groups: {orphan_groups[:3]}",
                action="Please verify that every NVFP4 packed tensor has matching scale sidecars.",
            )

    def _dequantize_mxfp8_weights(self, raw_weights: Dict[str, torch.Tensor], dtype: torch.dtype) -> None:
        """Dequantize MXFP8 blocks in place and cast them to the model dtype.

        Handles both HF-style ``.weight_scale_inv`` sidecars and AscendV1 deploy
        ``.weight_scale`` sidecars (E8M0 byte = exponent + 127).
        """
        for name in [key for key in raw_weights if key.endswith(MX_SCALE_SUFFIXES)]:
            scale_suffix = MX_SCALE_INV_SUFFIX if name.endswith(MX_SCALE_INV_SUFFIX) else MX_SCALE_SUFFIX
            weight_name = name[: -len(scale_suffix)] + ".weight"
            weight = raw_weights.get(weight_name)
            if weight is None or weight.dtype not in _F8_DTYPES:
                continue
            raw_weights[weight_name] = _dequant_mxfp8_weight(weight, raw_weights[name]).to(dtype)
            del raw_weights[name]

    @lru_cache(maxsize=1)
    def _has_nvfp4_text_layers(self) -> bool:
        """True when the checkpoint keeps NVFP4 packed text-layer weights."""
        weight_map = self._get_weight_map()
        return any(key.startswith(_CKPT_LAYER_PREFIX) and key.endswith(NVFP4_PACKED_SUFFIX) for key in weight_map)

    @lru_cache(maxsize=1)
    def _has_mxfp8_text_layers(self) -> bool:
        """True when the checkpoint keeps MXFP8 ``weight_scale_inv`` sidecars."""
        weight_map = self._get_weight_map()
        return any(key.startswith(_CKPT_LAYER_PREFIX) and key.endswith(MX_SCALE_INV_SUFFIX) for key in weight_map)

    @staticmethod
    def _remap_layer_weights(
        raw_weights: Dict[str, torch.Tensor],
        idx: int,
        expert_range: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, torch.Tensor]:
        ckpt_prefix = f"language_model.model.layers.{idx}"
        state_dict = {}
        gate_proj_parts = {}
        up_proj_parts = {}
        expert_gate_parts = {}
        expert_up_parts = {}
        expert_down_parts = {}
        expert_start, expert_end = expert_range if expert_range is not None else (0, 0)

        for ckpt_name, tensor in raw_weights.items():
            rel = ckpt_name[len(ckpt_prefix) + 1 :]

            if rel.startswith("block_sparse_moe."):
                mlp_rel = "mlp." + rel[len("block_sparse_moe.") :]

                # EP keeps shared experts unstacked (gate_proj/up_proj) to match
                # UnstackedM3DenseMLP; only the fused layout needs packing.
                if expert_range is None:
                    if mlp_rel.startswith("mlp.shared_experts.gate_proj.weight"):
                        gate_proj_parts[mlp_rel] = tensor
                        continue
                    if mlp_rel.startswith("mlp.shared_experts.up_proj.weight"):
                        up_proj_parts[mlp_rel] = tensor
                        continue
                if mlp_rel.startswith("mlp.experts."):
                    parts = mlp_rel.split(".")
                    if len(parts) < 5:
                        get_logger().warning(
                            "Unexpected expert key in checkpoint layer %s: %s",
                            idx,
                            ckpt_name,
                        )
                        continue
                    expert_idx = int(parts[2])
                    if expert_range is not None:
                        # EP: emit only the local experts' per-linear weights.
                        if not expert_start <= expert_idx < expert_end:
                            continue
                        proj_name = {
                            "w1": "gate_proj",
                            "w3": "up_proj",
                            "w2": "down_proj",
                        }.get(parts[3])
                        if proj_name is not None and parts[4] == "weight":
                            state_dict[f"mlp.experts.{expert_idx}.{proj_name}.weight"] = tensor
                        else:
                            get_logger().warning(
                                "Unexpected expert key in checkpoint layer %s: %s",
                                idx,
                                ckpt_name,
                            )
                        continue
                    if parts[3] == "w1" and parts[4] == "weight":
                        expert_gate_parts[expert_idx] = tensor
                        continue
                    if parts[3] == "w3" and parts[4] == "weight":
                        expert_up_parts[expert_idx] = tensor
                        continue
                    if parts[3] == "w2" and parts[4] == "weight":
                        expert_down_parts[expert_idx] = tensor
                        continue

                if mlp_rel == "mlp.e_score_correction_bias":
                    if expert_range is None:
                        state_dict["mlp.gate.e_score_correction_bias"] = tensor
                    else:
                        # EP block keeps the bias on the block itself.
                        state_dict["mlp.e_score_correction_bias"] = tensor
                    continue

                state_dict[mlp_rel] = tensor
                continue

            if rel.startswith("mlp.gate_proj.weight"):
                gate_proj_parts[rel] = tensor
                continue
            if rel.startswith("mlp.up_proj.weight"):
                up_proj_parts[rel] = tensor
                continue

            # Indexer key remapping: checkpoint 用 index_q_proj, 模型用 indexer.q_proj
            if rel.startswith("self_attn.index_q_proj."):
                rel = "self_attn.indexer.q_proj." + rel[len("self_attn.index_q_proj.") :]
            elif rel.startswith("self_attn.index_k_proj."):
                rel = "self_attn.indexer.k_proj." + rel[len("self_attn.index_k_proj.") :]
            elif rel.startswith("self_attn.index_q_norm."):
                rel = "self_attn.indexer.q_norm." + rel[len("self_attn.index_q_norm.") :]
            elif rel.startswith("self_attn.index_k_norm."):
                rel = "self_attn.indexer.k_norm." + rel[len("self_attn.index_k_norm.") :]

            state_dict[rel] = tensor

        # Packing into fused 3D tensors only applies to the non-EP layout.
        if expert_range is None:
            for key in sorted(gate_proj_parts.keys()):
                base = key.replace("gate_proj.weight", "gate_up_proj.weight")
                gate_w = gate_proj_parts[key]
                up_key = key.replace("gate_proj.weight", "up_proj.weight")
                up_w = up_proj_parts.get(up_key)
                if up_w is not None:
                    state_dict[base] = torch.cat([gate_w, up_w], dim=0)
                else:
                    state_dict[base] = gate_w

            if expert_gate_parts and expert_up_parts:
                num_experts = max(expert_gate_parts.keys()) + 1
                inter_size = expert_gate_parts[0].shape[0]
                hidden_size = expert_gate_parts[0].shape[1]
                gate_up_3d = torch.empty(
                    num_experts,
                    2 * inter_size,
                    hidden_size,
                    dtype=expert_gate_parts[0].dtype,
                )
                for i in range(num_experts):
                    gate_up_3d[i, :inter_size, :] = expert_gate_parts[i]
                    gate_up_3d[i, inter_size:, :] = expert_up_parts[i]
                state_dict["mlp.experts.gate_up_proj"] = gate_up_3d

                down_3d = torch.empty(
                    num_experts,
                    hidden_size,
                    inter_size,
                    dtype=expert_down_parts[0].dtype,
                )
                for i in range(num_experts):
                    down_3d[i] = expert_down_parts[i]
                state_dict["mlp.experts.down_proj"] = down_3d

        return state_dict

    def _load_decoder_if_not_exist(self, model: nn.Module, name: str, idx: int) -> nn.Module:
        try:
            decoder = model.get_submodule(name)
            try:
                _ = decoder.input_layernorm.weight.device
                get_logger().debug("Layer %s already loaded", idx)
                return decoder
            except RuntimeError:
                pass
        except AttributeError:
            pass

        get_logger().debug("Loading MiniMax-M3 decoder layer %s...", idx)

        decoder = self._build_decoder_layer(idx)

        module_list: nn.ModuleList = model.model.language_model.layers
        if len(module_list) <= idx:
            module_list.append(decoder)
        else:
            module_list[idx] = decoder

        get_logger().debug("Decoder layer %s loaded successfully", idx)

        self._postprocess_decoder_layer(decoder, idx)
        return decoder

    def _build_decoder_layer(self, idx: int) -> nn.Module:
        """Construct one decoder layer and load its weights from the checkpoint.

        Under expert parallelism the MoE block is built EP-sharded, so only the
        local experts are ever materialized (see ``_get_ep_expert_range``).
        """
        # EP: shard routed experts across ranks for this layer, if active.
        expert_range = self._get_ep_expert_range() if self._is_moe_layer(idx) else None

        with patch.object(nn.Linear, "reset_parameters", lambda _self: None):
            if expert_range is not None:
                # Build the transformers layer with a parameter-less Experts
                # placeholder so the full 3D expert tensors are never allocated,
                # then swap in the EP-sharded MoE block before loading weights.
                with patch.object(m3_modeling, "MiniMaxM3VLExperts", _EmptyM3Experts):
                    decoder = MiniMaxM3VLDecoderLayer(self.config.text_config, layer_idx=idx)
                dtype = next(decoder.parameters()).dtype
                decoder.mlp = UnstackedM3MoeBlock(
                    self.config.text_config,
                    expert_range=expert_range,
                    dtype=dtype,
                    layer_idx=idx,
                )
            else:
                decoder = MiniMaxM3VLDecoderLayer(self.config.text_config, layer_idx=idx)

            raw_weights = self._load_raw_weights_for_layer(idx, expert_range=expert_range)
            state_dict = self._remap_layer_weights(raw_weights, idx, expert_range=expert_range)

            missing, unexpected = decoder.load_state_dict(state_dict, strict=False)
            if unexpected:
                get_logger().warning("Unexpected keys when loading layer %s: %s", idx, unexpected)
            if missing:
                get_logger().debug("Missing keys when loading layer %s: %s", idx, missing)

            decoder.eval()

        return decoder

    def _convert_single_moe_layer(self, layer: nn.Module, layer_idx: int):
        original_moe_block = layer.mlp
        if not isinstance(original_moe_block, MiniMaxM3VLSparseMoeBlock):
            get_logger().warning(
                "Layer %s MLP is not a MiniMaxM3VLSparseMoeBlock, skipping conversion. Got: %s",
                layer_idx,
                type(original_moe_block),
            )
            return

        unstacked_moe_block = UnstackedM3MoeBlock(self.config.text_config, original_moe_block, copy_weights=False)
        unstacked_moe_block._transform_weights_from_original(original_moe_block, in_place=True)
        unstacked_moe_block.eval()
        layer.mlp = unstacked_moe_block

        del original_moe_block
        gc.collect()

    def _postprocess_decoder_layer(self, decoder: nn.Module, layer_idx: int) -> None:
        """统一处理 decoder layer 的后处理：RMSNorm 替换、MoE/dense 转换、e_score_correction_bias 转 parameter"""
        # 1. RMSNorm 替换（MiniMaxM3VLRMSNorm → _StandardRMSNorm +1）
        for sub_name, sub_module in decoder.named_modules():
            if isinstance(sub_module, MiniMaxM3VLRMSNorm):
                new_module = _StandardRMSNorm(sub_module.weight.shape[0], sub_module.eps)
                new_module.weight.data = sub_module.weight.data.float() + 1
                decoder.set_submodule(sub_name, new_module)

        # 2. MoE / dense 转换
        if self._is_moe_layer(layer_idx):
            if isinstance(getattr(decoder, "mlp", None), UnstackedM3MoeBlock):
                get_logger().debug(
                    "Layer %s MoE block is already EP-sharded, skipping conversion",
                    layer_idx,
                )
            else:
                get_logger().debug(
                    "Layer %s is a MoE layer, performing architecture adaptation...",
                    layer_idx,
                )
                self._convert_single_moe_layer(decoder, layer_idx)
                get_logger().debug("Layer %s architecture adaptation completed", layer_idx)
        else:
            get_logger().debug(
                "Layer %s is a dense layer, performing architecture adaptation...",
                layer_idx,
            )
            self._convert_single_dense_layer(decoder, layer_idx)
            get_logger().debug("Layer %s architecture adaptation completed", layer_idx)

        # 3. e_score_correction_bias: UnstackedM3MoeBlock 中为 buffer，转为 parameter 才能导出
        if hasattr(decoder, "mlp") and hasattr(decoder.mlp, "e_score_correction_bias"):
            buf = decoder.mlp.e_score_correction_bias
            if isinstance(buf, torch.Tensor) and not isinstance(buf, nn.Parameter):
                del decoder.mlp.e_score_correction_bias
                decoder.mlp.register_parameter("e_score_correction_bias", nn.Parameter(buf.detach()))

    def _convert_single_dense_layer(self, layer: nn.Module, layer_idx: int):
        original_mlp = layer.mlp
        if not isinstance(original_mlp, MiniMaxM3VLDenseMLP):
            get_logger().warning(
                "Layer %s MLP is not a MiniMaxM3VLDenseMLP, skipping conversion. Got: %s",
                layer_idx,
                type(original_mlp),
            )
            return

        text_config = self.config.text_config
        dense_inter = getattr(text_config, "dense_intermediate_size", text_config.intermediate_size)
        unstacked = UnstackedM3DenseMLP(
            text_config.hidden_size,
            dense_inter,
            getattr(text_config, "swiglu_alpha", 1.702),
            getattr(text_config, "swiglu_limit", 7.0),
        )
        with torch.no_grad():
            gate_up_weight = original_mlp.gate_up_proj.weight.data.cpu()
            unstacked.gate_proj.weight = nn.Parameter(gate_up_weight[:dense_inter, :].contiguous(), requires_grad=False)
            unstacked.up_proj.weight = nn.Parameter(gate_up_weight[dense_inter:, :].contiguous(), requires_grad=False)
            unstacked.down_proj.weight = nn.Parameter(
                original_mlp.down_proj.weight.data.cpu().contiguous(),
                requires_grad=False,
            )
        unstacked.eval()
        layer.mlp = unstacked

        del original_mlp
        gc.collect()

    def _is_moe_layer(self, layer_idx: int) -> bool:
        text_config = self.config.text_config
        mlp_layer_types = getattr(text_config, "mlp_layer_types", None)
        if isinstance(mlp_layer_types, list) and layer_idx < len(mlp_layer_types):
            return mlp_layer_types[layer_idx] == "sparse"
        moe_freq = getattr(text_config, "moe_layer_freq", None)
        if isinstance(moe_freq, list) and layer_idx < len(moe_freq):
            return bool(moe_freq[layer_idx])
        return layer_idx >= getattr(text_config, "first_k_dense_replace", 0)

    def _get_num_experts(self) -> int:
        text_config = self.config.text_config
        return getattr(
            text_config,
            "num_local_experts",
            getattr(text_config, "n_routed_experts", 128),
        )

    def _get_ep_expert_range(self) -> Optional[Tuple[int, int]]:
        """Return the local expert range when EP is active, otherwise ``None``.

        ``resolve_expert_ep_range`` degrades to the full range in a single
        process, which keeps the non-EP code path unchanged.
        """
        total_experts = self._get_num_experts()
        _, _, start, end = resolve_expert_ep_range(total_experts)
        if end - start >= total_experts:
            return None
        return start, end

    def _get_mapping_expert_range(self) -> Tuple[int, int]:
        """Expert range used by quantization mappings (local range under EP)."""
        return resolve_expert_ep_range(self._get_num_experts())[2:]

    def _saved_key_for_param(self, model: nn.Module, param_name: str) -> Optional[str]:
        """Map an in-memory parameter name to its AscendV1 checkpoint key.

        The saver visits the vision tower with the relative prefix
        ``vision_tower.*`` (not ``model.vision_tower.*``), so mirror that before
        applying the save-side renaming rules.
        """
        module_name, _, attr = param_name.rpartition(".")
        try:
            module = model.get_submodule(module_name) if module_name else model
        except AttributeError:
            return None

        lookup_name = module_name
        if lookup_name.startswith("model.vision_tower."):
            lookup_name = "vision_tower." + lookup_name[len("model.vision_tower.") :]

        renamed = self.ascendv1_save_module_preprocess(lookup_name, module, model)
        saved_prefix = renamed[0] if renamed else lookup_name
        return f"{saved_prefix}.{attr}" if saved_prefix else attr

    def _load_non_layer_weights(self, model: nn.Module) -> None:
        """Load embed/vision/projector/lm_head weights from an AscendV1 FLOAT checkpoint.

        Decoder layers are intentionally skipped: they are loaded lazily (and
        EP-sharded) by ``_build_decoder_layer``.
        """
        weight_map = self._get_weight_map()
        shard_to_params: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        for name, _ in model.named_parameters():
            if name.startswith(TEXT_LAYER_PREFIX):
                continue
            key = self._saved_key_for_param(model, name)
            if key is None:
                continue
            shard = weight_map.get(key)
            if shard is None:
                continue
            shard_to_params[shard].append((name, key))

        loaded = set()
        for shard, pairs in shard_to_params.items():
            shard_path = os.path.join(os.fspath(self.model_path), shard)
            shard_path = get_valid_read_path(shard_path, extensions="safetensors", size_max=MAX_READ_FILE_SIZE_32G)
            with safe_open(shard_path, framework="pt", device="cpu") as handle:
                available = set(handle.keys())
                for name, key in pairs:
                    if key not in available:
                        continue
                    model.get_parameter(name).data.copy_(handle.get_tensor(key))
                    loaded.add(name)

        missing = [
            name
            for name, _ in model.named_parameters()
            if not name.startswith(TEXT_LAYER_PREFIX) and name not in loaded
        ]
        if missing:
            get_logger().warning(
                "AscendV1 FLOAT input: %d non-layer parameters were not found in the checkpoint (e.g. %s)",
                len(missing),
                missing[:5],
            )
        else:
            get_logger().info("AscendV1 FLOAT input: loaded all non-layer parameters")

    def _build_model_from_ascendv1(self, ep_layer_0: bool) -> nn.Module:
        """Build the model skeleton from config for an AscendV1 FLOAT checkpoint."""
        from transformers import MiniMaxM3SparseForConditionalGeneration

        get_logger().info(
            "Building MiniMax-M3 skeleton from config (AscendV1 FLOAT input); decoder layers are loaded on demand"
        )
        dtype = self.get_global_model_torch_dtype()
        if dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            dtype = torch.float32

        previous_dtype = torch.get_default_dtype()
        experts_patch = (
            patch.object(m3_modeling, "MiniMaxM3VLExperts", _EmptyM3Experts) if ep_layer_0 else nullcontext()
        )
        torch.set_default_dtype(dtype)
        try:
            with experts_patch:
                model = MiniMaxM3SparseForConditionalGeneration(self.config).eval()
        finally:
            torch.set_default_dtype(previous_dtype)

        self._load_non_layer_weights(model)
        return model

    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        try:
            from transformers import MiniMaxM3SparseForConditionalGeneration
            from transformers.models.minimax_m3_vl.configuration_minimax_m3_vl import (
                MiniMaxM3VLVisionConfig,
                MiniMaxM3VLTextConfig,
            )
        except ImportError as e:
            raise InvalidModelError(
                "Failed to import MiniMaxM3SparseForConditionalGeneration. "
                "Please install transformers with MiniMax-M3 support.",
                action="pip install transformers with minimax_m3_vl support",
            ) from e

        get_logger().info("Initializing MiniMax-M3 model with v1 framework (layer-wise loading)...")

        if not isinstance(self.config.vision_config, MiniMaxM3VLVisionConfig):
            get_logger().info(
                "Converting vision_config from %s to MiniMaxM3VLVisionConfig",
                type(self.config.vision_config),
            )
            if isinstance(self.config.vision_config, dict):
                self.config.vision_config = MiniMaxM3VLVisionConfig(**self.config.vision_config)
            else:
                self.config.vision_config = MiniMaxM3VLVisionConfig()

        if not isinstance(self.config.text_config, MiniMaxM3VLTextConfig):
            get_logger().info(
                "Converting text_config from %s to MiniMaxM3VLTextConfig",
                type(self.config.text_config),
            )
            if isinstance(self.config.text_config, dict):
                self.config.text_config = MiniMaxM3VLTextConfig(**self.config.text_config)
            elif hasattr(self.config.text_config, "to_dict"):
                self.config.text_config = MiniMaxM3VLTextConfig(**self.config.text_config.to_dict())
            else:
                self.config.text_config = MiniMaxM3VLTextConfig()

        mlp_layer_types = getattr(self.config.text_config, "mlp_layer_types", None)
        if mlp_layer_types is not None and "sparse" in mlp_layer_types:
            config_path = os.path.join(self.model_path, "config.json")
            raw = json_safe_load(config_path)
            raw_text = raw.get("text_config", {})
            moe_freq = raw_text.get("moe_layer_freq")
            if moe_freq and len(moe_freq) == self.config.text_config.num_hidden_layers:
                self.config.text_config.mlp_layer_types = ["sparse" if f else "dense" for f in moe_freq]

        if not hasattr(self.config, "merged_hidden_size"):
            self.config.merged_hidden_size = self.config.text_config.hidden_size * (
                self.config.vision_config.spatial_merge_size**2
            )
            get_logger().info("Set config.merged_hidden_size = %s", self.config.merged_hidden_size)

        origin_layers = self.config.text_config.num_hidden_layers
        get_logger().info("Model with %s text layers", origin_layers)

        self.config.text_config.num_hidden_layers = 1
        self.config.text_config._attn_implementation = "eager"
        self.config.use_cache = False

        self.model_path = get_valid_read_path(str(self.model_path), is_dir=True, check_user_stat=True)

        # EP: avoid allocating the full 3D expert tensors of the first layer
        # while building the model; the layer is rebuilt with only the local
        # expert shard below.
        ep_layer_0 = self._is_moe_layer(0) and self._get_ep_expert_range() is not None
        ascendv1_input = self._is_ascendv1_float_input()

        get_logger().info("Loading vision encoder and first text decoder layer...")
        if ascendv1_input:
            model = self._build_model_from_ascendv1(ep_layer_0)
        else:
            experts_patch = (
                patch.object(m3_modeling, "MiniMaxM3VLExperts", _EmptyM3Experts) if ep_layer_0 else nullcontext()
            )
            with experts_patch:
                model = MiniMaxM3SparseForConditionalGeneration.from_pretrained(  # nosec
                    self.model_path,
                    config=self.config,
                    trust_remote_code=self.trust_remote_code,
                    torch_dtype="auto",
                    local_files_only=True,
                    device_map="cpu",
                    attn_implementation="eager",
                ).eval()

        self.config.text_config.num_hidden_layers = origin_layers
        self.config.text_config._attn_implementation = "eager"

        if hasattr(model.config.text_config, "num_attention_heads"):
            model.config.num_attention_heads = model.config.text_config.num_attention_heads
            get_logger().info(
                "Set model.config.num_attention_heads = %s",
                model.config.num_attention_heads,
            )
        if hasattr(model.config.text_config, "num_key_value_heads"):
            model.config.num_key_value_heads = model.config.text_config.num_key_value_heads
            get_logger().info(
                "Set model.config.num_key_value_heads = %s",
                model.config.num_key_value_heads,
            )

        get_logger().info(
            "Model initialized with %s layers (1 loaded, others will be loaded on-demand)",
            origin_layers,
        )

        mxfp8_input = self._has_mxfp8_text_layers()
        nvfp4_input = self._has_nvfp4_text_layers()
        if ascendv1_input or ep_layer_0 or mxfp8_input or nvfp4_input:
            get_logger().info(
                "Rebuilding first text decoder layer from checkpoint weights (ascendv1=%s, ep=%s, mxfp8=%s, nvfp4=%s)",
                ascendv1_input,
                ep_layer_0,
                mxfp8_input,
                nvfp4_input,
            )
            decoder_layer_0 = self._build_decoder_layer(0)
            model.model.language_model.layers[0] = decoder_layer_0
        else:
            decoder_layer_0 = model.model.language_model.layers[0]
        self._postprocess_decoder_layer(decoder_layer_0, 0)

        # The final norm uses the Gemma-style `weight + 1` convention.  Convert
        # it to the standard RMSNorm the QuaRot norm-fusion expects (it is not
        # covered by `_postprocess_decoder_layer`); the AscendV1 saver converts
        # it back with `-1` on save.
        self._convert_final_norm(model)

        return model

    @staticmethod
    def _convert_final_norm(model: nn.Module) -> None:
        language_model = getattr(getattr(model, "model", None), "language_model", None)
        norm = getattr(language_model, "norm", None)
        if not isinstance(norm, MiniMaxM3VLRMSNorm):
            return
        new_norm = _StandardRMSNorm(norm.weight.shape[0], norm.eps)
        new_norm.weight.data = norm.weight.data.float() + 1
        language_model.norm = new_norm

    def generate_decoder_layer(self, model: nn.Module) -> Generator[Tuple[str, nn.Module], None, None]:
        num_layers = self.config.text_config.num_hidden_layers
        for layer_idx in range(num_layers):
            name = f"model.language_model.layers.{layer_idx}"
            layer = self._load_decoder_if_not_exist(model, name, layer_idx)
            yield name, layer

    def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
        get_logger().info("Processing vision encoder...")
        yield ProcessRequest(
            name="vision_tower",
            module=model.model.vision_tower,
            args=(),
            kwargs={},
        )

        get_logger().info("Processing text decoder layers...")
        yield from generated_decoder_layer_visit_func(
            model,
            transformer_blocks=self.generate_decoder_layer(model),
        )

    def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
        sample = inputs[0] if isinstance(inputs, list) else inputs
        input_ids = sample["input_ids"]
        attention_mask = sample.get("attention_mask")

        pixel_values = sample.get("pixel_values")
        image_grid_thw = sample.get("image_grid_thw")

        # MiniMax-M3 当前只支持纯文本校准；带图样本直接抛异常，避免 yield 空参数的
        # vision_tower 被 BaseProcessor 静默跳过 forward，导致输出数量为 0。
        if pixel_values is not None or image_grid_thw is not None:
            raise UnsupportedError(
                "MiniMax-M3 adapter does not support image calibration yet.",
                action="Use text-only calibration data without 'pixel_values'/'image_grid_thw'.",
            )

        # embed_tokens 直接内联调用（不 yield），匹配 visit 无 embed_tokens
        inputs_embeds = model.model.language_model.embed_tokens(input_ids)

        from transformers.masking_utils import create_causal_mask

        cache_position = torch.arange(0, inputs_embeds.shape[1], device=inputs_embeds.device)
        position_ids = cache_position.unsqueeze(0)

        causal_mask = create_causal_mask(
            config=model.config.text_config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=None,
            position_ids=position_ids,
        )

        position_embeddings = model.model.language_model.rotary_emb(inputs_embeds, position_ids)

        hidden_states = inputs_embeds
        for name, layer in self.generate_decoder_layer(model):
            hidden_states = yield ProcessRequest(
                name=name,
                module=layer,
                args=(hidden_states,),
                kwargs={
                    "attention_mask": causal_mask,
                    "position_ids": position_ids,
                    "cache_position": cache_position,
                    "position_embeddings": position_embeddings,
                    "past_key_values": None,
                    "use_cache": False,
                },
            )

        hidden_states = model.model.language_model.norm(hidden_states)

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        model.config.use_cache = need_kv_cache
        get_logger().info("KV cache %s", "enabled" if need_kv_cache else "disabled")

    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(  # nosec
                self.model_path,
                config=self.config,
                trust_remote_code=self.trust_remote_code,
                local_files_only=True,
                use_fast=False,
                legacy=False,
            )
        processed = []
        for text in dataset:
            if isinstance(text, dict):
                text = text.get("text") or text.get("prompt") or text.get("inputs_pretokenized") or str(text)
            inputs = self._tokenizer(str(text), return_tensors="pt").to(_device_name(device))
            processed.append(
                {
                    "input_ids": inputs["input_ids"],
                    "attention_mask": inputs["attention_mask"],
                }
            )
        return processed

    @staticmethod
    def _load_output_weight_map(save_directory: str) -> Tuple[Dict[str, Any], str]:
        index_path = os.path.join(save_directory, "quant_model_weights.safetensors.index.json")
        if os.path.exists(index_path):
            return json_safe_load(index_path), index_path

        single_file = os.path.join(save_directory, "quant_model_weights.safetensors")
        if not os.path.exists(single_file):
            return {"metadata": {"total_size": 0}, "weight_map": {}}, index_path

        with safe_open(single_file, framework="pt", device="cpu") as handle:
            weight_map = {key: os.path.basename(single_file) for key in handle.keys()}
        total_size = os.path.getsize(single_file)
        return {
            "metadata": {"total_size": total_size},
            "weight_map": weight_map,
        }, index_path

    def ascendv1_save_module_preprocess(
        self, prefix: str, module: nn.Module, model: nn.Module
    ) -> Tuple[str, nn.Module]:
        # RMSNorm / RMSNormBias（iter_smooth 替换后）→ _StandardRMSNorm，再走下方 -1 统一保存
        if type(module).__name__ in ("RMSNorm", "RMSNormBias"):
            get_logger().debug(
                "[SavePreprocess] %s → _StandardRMSNorm: %s  w.mean=%.4f",
                type(module).__name__,
                prefix,
                module.weight.data.float().mean().item(),
            )
            orig_w = module.weight.data.float()
            module = _StandardRMSNorm(orig_w.shape[0], getattr(module, "variance_epsilon", 1e-6))
            module.weight.data = orig_w
        if isinstance(module, _StandardRMSNorm):
            w_before = module.weight.data.float().mean().item()
            new_module = MiniMaxM3VLRMSNorm(module.weight.shape[0], module.variance_epsilon)
            new_module.weight.data = module.weight.data.float().sub(1).to(module.weight.dtype)
            w_after = new_module.weight.data.float().mean().item()
            get_logger().debug(
                "[SavePreprocess] _StandardRMSNorm → MiniMaxM3VLRMSNorm -1: %s  w.mean=%.4f → %.4f",
                prefix,
                w_before,
                w_after,
            )
            module = new_module

        # 再应用命名规则（仅影响保存路径，不影响模型结构）

        # 1. indexer 展平：self_attn.indexer.q_proj → self_attn.index_q_proj
        prefix = re.sub(
            r"\.indexer\.(q_proj|k_proj|q_norm|k_norm)([\.\s]|$)",
            r".index_\1\2",
            prefix,
        )

        # 2. lm_head 补前缀：lm_head → language_model.lm_head
        if prefix == "lm_head":
            prefix = "language_model.lm_head"

        # 3. model.language_model.* → language_model.model.*
        prefix = re.sub(r"^model\.language_model\.", "language_model.model.", prefix)

        # 4. model.vision_tower.* → vision_tower.*（先去掉 model. 前缀，
        #    否则下面按 vision_tower.* 匹配的嵌套层规则不会生效）
        if prefix.startswith("model.vision_tower."):
            prefix = "vision_tower." + prefix[len("model.vision_tower.") :]

        # 5. vision_tower.* → 加上 vision_model 嵌套层（prefix 可能含或不含后续后缀）
        if prefix.startswith("vision_tower.layers"):
            prefix = "vision_tower.vision_model.encoder.layers" + prefix[len("vision_tower.layers") :]
        elif prefix.startswith("vision_tower.embeddings.proj"):
            prefix = (
                "vision_tower.vision_model.embeddings.patch_embedding" + prefix[len("vision_tower.embeddings.proj") :]
            )
        elif prefix.startswith("vision_tower.pre_layrnorm"):
            prefix = "vision_tower.vision_model.pre_layrnorm" + prefix[len("vision_tower.pre_layrnorm") :]

        # 6. multi_modal_projector 下的 merge_linear → patch_merge_mlp.linear
        #    prefix 可能带 model. 也可能不带，分别处理
        if prefix.startswith("multi_modal_projector.merge_linear_1") or prefix.startswith(
            "model.multi_modal_projector.merge_linear_1"
        ):
            get_logger().debug("Renaming projector merge_linear_1: %s", prefix)
            if prefix.startswith("model."):
                prefix = "patch_merge_mlp.linear_1" + prefix[len("model.multi_modal_projector.merge_linear_1") :]
            else:
                prefix = "patch_merge_mlp.linear_1" + prefix[len("multi_modal_projector.merge_linear_1") :]
        elif prefix.startswith("multi_modal_projector.merge_linear_2") or prefix.startswith(
            "model.multi_modal_projector.merge_linear_2"
        ):
            if prefix.startswith("model."):
                prefix = "patch_merge_mlp.linear_2" + prefix[len("model.multi_modal_projector.merge_linear_2") :]
            else:
                prefix = "patch_merge_mlp.linear_2" + prefix[len("multi_modal_projector.merge_linear_2") :]
        elif prefix.startswith("model.multi_modal_projector."):
            prefix = "multi_modal_projector." + prefix[len("model.multi_modal_projector.") :]

        # 7. MoE layer 重命名：mlp → block_sparse_moe，专家 gate_proj/up_proj/down_proj → w1/w3/w2
        moe_match = re.match(r"^language_model\.model\.layers\.(\d+)\.mlp(?:\.(.+))?$", prefix)
        if moe_match:
            layer_idx = int(moe_match.group(1))
            if self._is_moe_layer(layer_idx):
                rest = moe_match.group(2)
                if rest is not None:
                    # 单个 expert 权重重命名：gate_proj/up_proj/down_proj → w1/w3/w2
                    rest = re.sub(
                        r"\bexperts\.\d+\.gate_proj\b",
                        lambda m: m.group(0).replace("gate_proj", "w1"),
                        rest,
                    )
                    rest = re.sub(
                        r"\bexperts\.\d+\.up_proj\b",
                        lambda m: m.group(0).replace("up_proj", "w3"),
                        rest,
                    )
                    rest = re.sub(
                        r"\bexperts\.\d+\.down_proj\b",
                        lambda m: m.group(0).replace("down_proj", "w2"),
                        rest,
                    )
                # mlp → block_sparse_moe
                prefix = f"language_model.model.layers.{layer_idx}.block_sparse_moe"
                prefix = f"{prefix}.{rest}" if rest else prefix

        return prefix, module

    def ascendv1_save_postprocess(self, model: nn.Module, save_directory: str) -> None:
        # The DSpark draft head lives in separate shards that the main saver
        # never visits.  Preserve it in the output as a float BF16 artifact.
        # QuaRot only rotates the backbone: the draft keeps the original basis,
        # so it is exported without any extra rotation.
        export_dspark(self.model_path, save_directory)

        # vLLM-Ascend needs this metadata to select the INT8 dynamic Indexer
        # kernel. Match only Indexer insertion points so ordinary W8A8 linear
        # activation quantizers do not accidentally set this flag.
        from msmodelslim.core import quantization_schema as qir

        has_dynamic_indexer = any(
            "indexer" in name
            and name.rsplit(".", 1)[-1] in ("fa_q", "fa_k")
            and isinstance(module, qir.FakeQuantActivationPerToken)
            for name, module in model.named_modules()
        )
        if has_dynamic_indexer:
            description_file = os.path.join(save_directory, "quant_model_description.json")
            description_data = json_safe_load(description_file, check_user_stat=False)
            if description_data.get("indexer_quant_type") != "INT8_DYNAMIC":
                description_data["indexer_quant_type"] = "INT8_DYNAMIC"
                json_safe_dump(description_data, description_file, indent=2, check_user_stat=False)

    def inject_fa3_placeholders(
        self,
        root_name: str,
        root_module: nn.Module,
        should_inject: Callable[[str], bool],
    ) -> None:
        """Inject FA quantization insertion points into MiniMax-M3 text attention.

        The upstream MiniMax-M3 attention has no generic FA3 hook.  Wrap its
        forward function at the same positions used by the reference
        implementation, then let ``fa3_quant`` replace the transparent
        placeholders with observers or fake-quant IR modules.  The sparse
        indexer has a Q/K-only selection branch, so only those two insertion
        points are added there.
        """

        def _wrap_attention_forward(attn_mod: nn.Module) -> None:
            def new_forward(
                self,
                hidden_states: torch.Tensor,
                position_embeddings,
                attention_mask,
                past_key_values=None,
                **kwargs,
            ):
                input_shape = hidden_states.shape[:-1]
                hidden_shape = (*input_shape, -1, self.head_dim)

                query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
                key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
                value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

                cos, sin = position_embeddings
                query_states, key_states = m3_modeling.apply_rotary_pos_emb(query_states, key_states, cos, sin)

                if past_key_values is not None:
                    key_states, value_states = past_key_values.update(
                        key_states,
                        value_states,
                        self.layer_idx,
                    )

                attention_interface = m3_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
                    self.config._attn_implementation,
                    m3_modeling.eager_attention_forward,
                )
                block_indices = None
                if self.indexer is not None:
                    position_ids = kwargs.get("position_ids")
                    if position_ids is None:
                        position_ids = torch.arange(
                            key_states.shape[2] - query_states.shape[2],
                            key_states.shape[2],
                            device=query_states.device,
                        )
                    position_ids = (position_ids if position_ids.ndim > 1 else position_ids.unsqueeze(0)).expand(
                        query_states.shape[0], -1
                    )
                    block_indices = self.indexer(
                        hidden_states,
                        position_embeddings,
                        past_key_values,
                        position_ids,
                    )
                    if self.config._attn_implementation in ("eager", "sdpa"):
                        attention_mask = self.indexer.build_block_mask(
                            block_indices,
                            attention_mask,
                            key_states.shape[2],
                            query_states.dtype,
                            query_states.device,
                            position_ids,
                        )

                # 与仓库现有 FA3 adapter 保持一致：cache update 之后、attention kernel 之前量化。
                if hasattr(self, "fa_q"):
                    query_states = self.fa_q(query_states)
                if hasattr(self, "fa_k"):
                    key_states = self.fa_k(key_states)
                if hasattr(self, "fa_v"):
                    value_states = self.fa_v(value_states)

                attn_output, attn_weights = attention_interface(
                    self,
                    query_states,
                    key_states,
                    value_states,
                    attention_mask,
                    dropout=0.0 if not self.training else self.attention_dropout,
                    scaling=self.scaling,
                    block_indices=block_indices,
                    **kwargs,
                )
                attn_output = attn_output.reshape(*input_shape, -1).contiguous()
                return self.o_proj(attn_output), attn_weights

            # pylint: disable=no-value-for-parameter
            attn_mod.forward = new_forward.__get__(attn_mod, attn_mod.__class__)

        def _wrap_indexer_forward(indexer_mod: nn.Module) -> None:
            def new_forward(
                self,
                hidden_states: torch.Tensor,
                position_embeddings,
                past_key_values,
                position_ids: torch.Tensor,
            ):
                batch, q_len, _ = hidden_states.shape
                idx_q = self.q_proj(hidden_states).view(batch, q_len, -1, self.head_dim)
                idx_q = self.q_norm(idx_q).transpose(1, 2)
                idx_k = self.k_proj(hidden_states).view(batch, q_len, 1, self.head_dim)
                idx_k = self.k_norm(idx_k).transpose(1, 2)

                cos, sin = position_embeddings
                idx_q, idx_k = m3_modeling.apply_rotary_pos_emb(
                    idx_q,
                    idx_k,
                    cos[..., : self.head_dim],
                    sin[..., : self.head_dim],
                )

                if past_key_values is not None:
                    idx_k = past_key_values.layers[self.layer_idx].update_index(idx_k)

                # 与主 Attention 一致，在 cache update 之后、index score 之前量化。
                if hasattr(self, "fa_q"):
                    idx_q = self.fa_q(idx_q)
                if hasattr(self, "fa_k"):
                    idx_k = self.fa_k(idx_k)

                k_len = idx_k.shape[2]
                num_key_blocks = -(-k_len // self.block_size)
                pad = num_key_blocks * self.block_size - k_len

                scores = torch.matmul(idx_q.float(), idx_k.float().transpose(-1, -2))
                k_positions = torch.arange(k_len, device=idx_q.device)
                token_future = k_positions[None, None, None, :] > position_ids[:, None, :, None]
                scores = scores.masked_fill(token_future, float("-inf"))
                if pad:
                    scores = F.pad(scores, (0, pad), value=float("-inf"))
                scores = scores.view(batch, self.num_heads, q_len, num_key_blocks, self.block_size)
                block_scores = scores.amax(dim=-1)
                preserve_indexer_heads = _uses_per_head_indexer_block_mask()
                if not preserve_indexer_heads:
                    # transformers 5.12 expects [B, Sq, topk], so all heads share one block selection.
                    block_scores = block_scores.amax(dim=1)

                q_block = position_ids // self.block_size
                if self.local_blocks > 0:
                    local = torch.arange(self.local_blocks, device=idx_q.device)
                    local_idx = (q_block[..., None] - local.view(1, 1, -1)).clamp(min=0)
                    if preserve_indexer_heads:
                        # transformers 5.13+ selects blocks independently per indexer head.
                        local_idx = local_idx.unsqueeze(1).expand(-1, self.num_heads, -1, -1)
                    block_scores.scatter_(-1, local_idx, float("inf"))

                topk = min(self.topk_blocks, num_key_blocks)
                topk_scores, topk_indices = block_scores.topk(topk, dim=-1)
                return topk_indices.masked_fill(topk_scores == float("-inf"), -1)

            # pylint: disable=no-value-for-parameter
            indexer_mod.forward = new_forward.__get__(indexer_mod, indexer_mod.__class__)

        for name, module in root_module.named_modules():
            module_type = module.__class__.__name__
            if module_type not in ("MiniMaxM3VLAttention", "MiniMaxM3VLIndexer"):
                continue
            full_name = ".".join(part for part in (root_name, name) if part)
            if not should_inject(full_name) or getattr(module, "_msmodelslim_fa3_wrapped", False):
                continue

            prefix = f"{name}." if name else ""
            root_module.set_submodule(f"{prefix}fa_q", FA3QuantPlaceHolder(ratio=0.9999))
            root_module.set_submodule(f"{prefix}fa_k", FA3QuantPlaceHolder(ratio=0.9999))
            if module_type == "MiniMaxM3VLAttention":
                root_module.set_submodule(f"{prefix}fa_v", FA3QuantPlaceHolder(ratio=1.0))
                _wrap_attention_forward(module)
            else:
                _wrap_indexer_forward(module)
            module._msmodelslim_fa3_wrapped = True
            get_logger().info("Injected FA3 placeholders into %s", full_name)

    # ===== AttentionAnalysisInterface (attn --metrics mse) =====
    def get_attention_module_cls(self) -> str:
        """Only hook the main text attention; Indexer FA3 effects are included through its forward."""
        return "MiniMaxM3VLAttention"

    def get_attention_output_extractor(
        self,
    ) -> Callable[[Union[tuple, torch.Tensor]], torch.Tensor]:
        """Extract attention output from MiniMax's ``(attn_output, attn_weights)`` return value."""

        def _extract(
            attention_forward_output: Union[tuple, torch.Tensor],
        ) -> torch.Tensor:
            if isinstance(attention_forward_output, tuple):
                return attention_forward_output[0]
            return attention_forward_output

        return _extract

    def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
        adapter_config: List[AdapterConfig] = []
        text_config = self.config.text_config
        # EP: mappings must only enumerate experts that exist on this rank.
        expert_start, expert_end = self._get_mapping_expert_range()
        for layer_idx in range(text_config.num_hidden_layers):
            # 判断当前层是否有 sparse attention（indexer 仅存于 sparse 层）
            is_sparse = self._is_sparse_layer(layer_idx)
            attn_targets = [
                f"model.language_model.layers.{layer_idx}.self_attn.q_proj",
                f"model.language_model.layers.{layer_idx}.self_attn.k_proj",
                f"model.language_model.layers.{layer_idx}.self_attn.v_proj",
            ]
            if is_sparse:
                indexer_prefix = f"model.language_model.layers.{layer_idx}.self_attn.indexer"
                attn_targets.extend(
                    [
                        f"{indexer_prefix}.q_proj",
                        f"{indexer_prefix}.k_proj",
                    ]
                )
            norm_linear_attn = AdapterConfig(
                subgraph_type="norm-linear",
                mapping=MappingConfig(
                    source=f"model.language_model.layers.{layer_idx}.input_layernorm",
                    targets=attn_targets,
                ),
            )
            ov = AdapterConfig(
                subgraph_type="ov",
                mapping=MappingConfig(
                    source=f"model.language_model.layers.{layer_idx}.self_attn.v_proj",
                    targets=[f"model.language_model.layers.{layer_idx}.self_attn.o_proj"],
                ),
                extra_config={"group_method": "max"},
            )
            adapter_config.extend([norm_linear_attn, ov])

            if self._is_moe_layer(layer_idx):
                mlp_targets = []
                for i in range(expert_start, expert_end):
                    mlp_targets.append(f"model.language_model.layers.{layer_idx}.mlp.experts.{i}.gate_proj")
                    mlp_targets.append(f"model.language_model.layers.{layer_idx}.mlp.experts.{i}.up_proj")
                mlp_targets.append(f"model.language_model.layers.{layer_idx}.mlp.shared_experts.gate_proj")
                mlp_targets.append(f"model.language_model.layers.{layer_idx}.mlp.shared_experts.up_proj")
                mlp_targets.append(f"model.language_model.layers.{layer_idx}.mlp.gate")
                norm_linear_mlp = AdapterConfig(
                    subgraph_type="norm-linear",
                    mapping=MappingConfig(
                        source=f"model.language_model.layers.{layer_idx}.post_attention_layernorm",
                        targets=mlp_targets,
                    ),
                )
                adapter_config.append(norm_linear_mlp)
            else:
                norm_linear_mlp = AdapterConfig(
                    subgraph_type="norm-linear",
                    mapping=MappingConfig(
                        source=f"model.language_model.layers.{layer_idx}.post_attention_layernorm",
                        targets=[
                            f"model.language_model.layers.{layer_idx}.mlp.gate_proj",
                            f"model.language_model.layers.{layer_idx}.mlp.up_proj",
                        ],
                    ),
                )
                up_down = AdapterConfig(
                    subgraph_type="up-down",
                    mapping=MappingConfig(
                        source=f"model.language_model.layers.{layer_idx}.mlp.up_proj",
                        targets=[f"model.language_model.layers.{layer_idx}.mlp.down_proj"],
                    ),
                )
                adapter_config.extend([norm_linear_mlp, up_down])

        return adapter_config

    def _is_sparse_layer(self, layer_idx):
        """从原始 JSON 读取 sparse_attention_freq（MiniMaxM3VLTextConfig 会丢弃该字段）。"""
        try:
            raw = json_safe_load(os.path.join(self.model_path, "config.json"))
            sac = raw.get("text_config", {}).get("sparse_attention_config", {})
            freq = sac.get("sparse_attention_freq", [])
            return bool(freq and layer_idx < len(freq) and freq[layer_idx])
        except Exception:
            return False

    # ------------------------------------------------------------------ #
    # QuaRot mapping
    # ------------------------------------------------------------------ #

    def _get_hidden_size(self) -> int:
        return int(self.config.text_config.hidden_size)

    def _get_head_dim(self) -> int:
        text_config = self.config.text_config
        return int(
            getattr(
                text_config,
                "head_dim",
                text_config.hidden_size // text_config.num_attention_heads,
            )
        )

    @staticmethod
    def _check_rotation_size(name: str, size: int, block_size: int) -> None:
        if block_size == -1:
            return
        if block_size <= 0 or size % block_size != 0:
            raise UnsupportedError(
                f"{name}={size} is not divisible by QuaRot block_size={block_size}.",
                action="Use a power-of-two block_size dividing both hidden_size and head_dim.",
            )

    def get_ln_fuse_map(self) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
        """Fuse norms into their consumers before QuaRot.

        ``pre_run`` carries the final norm -> lm_head fusion: it must happen
        before lm_head (or anything else) is quantized, unlike the per-layer
        entries which the processor fuses right before each layer is quantized.
        """
        text_config = self.config.text_config
        expert_start, expert_end = self._get_mapping_expert_range()

        fused_map: Dict[str, List[str]] = {}
        for layer_idx in range(text_config.num_hidden_layers):
            layer = f"model.language_model.layers.{layer_idx}"
            attn_targets = [
                f"{layer}.self_attn.q_proj",
                f"{layer}.self_attn.k_proj",
                f"{layer}.self_attn.v_proj",
            ]
            if self._is_sparse_layer(layer_idx):
                attn_targets.extend(
                    [
                        f"{layer}.self_attn.indexer.q_proj",
                        f"{layer}.self_attn.indexer.k_proj",
                    ]
                )
            fused_map[f"{layer}.input_layernorm"] = attn_targets

            if self._is_moe_layer(layer_idx):
                mlp_targets = [
                    f"{layer}.mlp.gate",
                    f"{layer}.mlp.shared_experts.gate_proj",
                    f"{layer}.mlp.shared_experts.up_proj",
                ]
                for expert_idx in range(expert_start, expert_end):
                    expert = f"{layer}.mlp.experts.{expert_idx}"
                    mlp_targets.extend([f"{expert}.gate_proj", f"{expert}.up_proj"])
            else:
                mlp_targets = [f"{layer}.mlp.gate_proj", f"{layer}.mlp.up_proj"]
            fused_map[f"{layer}.post_attention_layernorm"] = mlp_targets

        pre_run_fused_ln = {"model.language_model.norm": ["lm_head"]}
        return pre_run_fused_ln, fused_map

    def get_bake_names(self) -> Tuple[List[str], List[str]]:
        # MiniMax-M3 uses Gemma-style RMSNorm (mean-free), so no mean baking.
        return [], []

    def get_rotate_map(
        self, block_size: int
    ) -> Tuple[List[QuaRotInterface.RotatePair], List[QuaRotInterface.RotatePair]]:
        """Global hidden rotation + the v/o head-dim rotation.

        Consumers of the residual stream (q/k/v, indexer q/k, router gate, MLP
        up/gate) are right-rotated; producers (o_proj, MLP down_proj, and the
        final visual projector) are left-rotated.  ``v_proj``/``o_proj``
        additionally get the head-dim rotation so the attention output still
        lands in the original basis.

        The DSpark draft is *not* part of the HF graph and lives in separate
        shards; it is not rotated at all and is exported in the original basis.
        """
        text_config = self.config.text_config
        hidden_size = self._get_hidden_size()
        head_dim = self._get_head_dim()
        self._check_rotation_size("hidden_size", hidden_size, block_size)
        self._check_rotation_size("head_dim", head_dim, block_size)

        rot = QuaRotInterface.get_rotate_command(
            mode=QuaRotInterface.QuaRotMode.HADAMARD,
            size=hidden_size,
            block_size=block_size,
        )
        rot_uv = QuaRotInterface.get_rotate_command(
            mode=QuaRotInterface.QuaRotMode.HADAMARD,
            size=head_dim,
            block_size=block_size,
        )

        # Both text embeddings and the final visual projector output enter the
        # same text residual stream, so rotate them into the same basis. The
        # vision tower keeps its own internal residual basis and is not rotated.
        pre_run = QuaRotInterface.RotatePair(
            left_rot={"model.multi_modal_projector.merge_linear_2": rot},
            right_rot={"model.language_model.embed_tokens": rot},
        )

        right_global: Dict[str, torch.Tensor] = {"lm_head": rot}
        left_global: Dict[str, torch.Tensor] = {}
        right_uv: Dict[str, torch.Tensor] = {}
        left_uv: Dict[str, torch.Tensor] = {}
        expert_start, expert_end = self._get_mapping_expert_range()

        for layer_idx in range(text_config.num_hidden_layers):
            layer = f"model.language_model.layers.{layer_idx}"
            attn = f"{layer}.self_attn"
            right_global[f"{attn}.q_proj"] = rot
            right_global[f"{attn}.k_proj"] = rot
            right_global[f"{attn}.v_proj"] = rot
            if self._is_sparse_layer(layer_idx):
                # The indexer reads the same residual stream as q/k/v.
                right_global[f"{attn}.indexer.q_proj"] = rot
                right_global[f"{attn}.indexer.k_proj"] = rot
            left_global[f"{attn}.o_proj"] = rot
            left_uv[f"{attn}.v_proj"] = rot_uv
            right_uv[f"{attn}.o_proj"] = rot_uv

            if self._is_moe_layer(layer_idx):
                right_global[f"{layer}.mlp.gate"] = rot
                right_global[f"{layer}.mlp.shared_experts.gate_proj"] = rot
                right_global[f"{layer}.mlp.shared_experts.up_proj"] = rot
                left_global[f"{layer}.mlp.shared_experts.down_proj"] = rot
                for expert_idx in range(expert_start, expert_end):
                    expert = f"{layer}.mlp.experts.{expert_idx}"
                    right_global[f"{expert}.gate_proj"] = rot
                    right_global[f"{expert}.up_proj"] = rot
                    left_global[f"{expert}.down_proj"] = rot
            else:
                right_global[f"{layer}.mlp.gate_proj"] = rot
                right_global[f"{layer}.mlp.up_proj"] = rot
                left_global[f"{layer}.mlp.down_proj"] = rot

        rotate_pairs = [
            QuaRotInterface.RotatePair(left_rot=left_global, right_rot=right_global),
            QuaRotInterface.RotatePair(left_rot=left_uv, right_rot=right_uv),
        ]
        return [pre_run], rotate_pairs
