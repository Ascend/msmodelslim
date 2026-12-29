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

import os
import re
from collections import defaultdict
from typing import Any, Dict, Iterator, List

import torch
from safetensors import safe_open
from torch import nn
from tqdm import tqdm

from msmodelslim.utils.exception import InvalidModelError
from msmodelslim.utils.logging import get_logger
from msmodelslim.utils.security import MAX_READ_FILE_SIZE_32G, get_valid_read_path, json_safe_dump, json_safe_load

from .convert_mxfp8_to_bf16 import VISUAL_PREFIX

_DAMP_GATE = re.compile(r"loop_damp_gates\.(\d+)(?=\.|$)")


class _JsonConfig:
    """Attribute view of a checkpoint ``config.json``.

    Official GLM-5.4 checkpoints use ``model_type=glm_loop``. That type is not
    registered until ``transformer.patch`` lands, and ``AutoConfig`` stops
    before any weight is read. This object carries the same fields without
    importing ``transformers.models.glm_loop``.
    """

    def __init__(self, data: Dict[str, Any]):
        for key, value in data.items():
            if key in ("text_config", "vision_config") and isinstance(value, dict):
                value = _JsonConfig(value)
            setattr(self, key, value)
        vision = getattr(self, "vision_config", None)
        if vision is not None and not hasattr(vision, "swiglu_limit"):
            vision.swiglu_limit = None
        if getattr(self, "dtype", None) is None and getattr(self, "torch_dtype", None) is None:
            text = getattr(self, "text_config", None)
            dtype = getattr(text, "dtype", None) or getattr(text, "torch_dtype", None)
            if dtype is not None:
                self.dtype = dtype


def config_from_checkpoint_json(model_path: str) -> _JsonConfig:
    config_path = os.path.join(str(model_path), "config.json")
    return _JsonConfig(json_safe_load(config_path))


def iter_checkpoint_keys(full_name: str) -> List[str]:
    """Candidate checkpoint names for a module or parameter.

    GLM-5.4 checkpoints may still use the pre-conversion names
    ``loop_region_gate_1_{c}`` and ``indexers_proj``.
    """
    bases = [full_name]
    language_prefix = "model.language_model."
    if full_name.startswith(language_prefix):
        bases.append(full_name[len(language_prefix) :])
        bases.append(full_name.replace("language_model.", "", 1))
    if full_name.startswith("model."):
        bases.append(full_name[len("model.") :])
    else:
        bases.append(f"model.{full_name}")

    ordered = []
    seen = set()

    def add(name: str) -> None:
        if name and name not in seen:
            seen.add(name)
            ordered.append(name)

    for base in bases:
        add(base)
        if ".indexer.weights_proj" in base:
            add(base.replace(".indexer.weights_proj", ".indexer.indexers_proj"))
            add(base.replace(".indexer.weights_proj", ".indexers_proj"))
        match = _DAMP_GATE.search(base)
        if match:
            alias = f"loop_region_gate_1_{match.group(1)}" + base[match.end() :]
            add(base[: match.start()] + alias)
            add(alias)
    return ordered


def read_state_dict(model_path, weight_map, module: nn.Module, prefix: str) -> Dict[str, torch.Tensor]:
    groups = defaultdict(list)
    for name, _ in module.named_parameters():
        full_name = f"{prefix}.{name}" if prefix else name
        lookup_name = next(
            (candidate for candidate in iter_checkpoint_keys(full_name) if candidate in weight_map), None
        )
        if lookup_name is None:
            continue
        groups[weight_map[lookup_name]].append((name, lookup_name))

    state_dict = {}
    for file_name in tqdm(groups, desc=f"Loading {prefix}"):
        file_path = get_valid_read_path(
            os.path.join(model_path, file_name),
            extensions="safetensors",
            size_max=MAX_READ_FILE_SIZE_32G,
        )
        with safe_open(file_path, framework="pt", device="cpu") as handle:
            for name, lookup_name in groups[file_name]:
                state_dict[name] = handle.get_tensor(lookup_name)
    return state_dict


def _iter_shard_paths(model_path) -> Iterator[str]:
    if not os.path.isdir(model_path):
        return
    for file_name in sorted(os.listdir(model_path)):
        if not file_name.endswith(".safetensors"):
            continue
        yield get_valid_read_path(
            os.path.join(model_path, file_name),
            extensions="safetensors",
            size_max=MAX_READ_FILE_SIZE_32G,
        )


def has_visual_weights(model_path) -> bool:
    """Check shard keys without materializing tensors when the index omits the vision tower."""
    for src_path in _iter_shard_paths(model_path):
        try:
            with safe_open(src_path, framework="pt", device="cpu") as handle:
                if any(key.startswith(VISUAL_PREFIX) for key in handle.keys()):
                    return True
        except Exception as err:  # pylint: disable=broad-except
            get_logger().debug("Skip %s when checking vision weights: %s", src_path, err)
    return False


def read_visual_state(model_path) -> Dict[str, torch.Tensor]:
    visual_state = {}
    for src_path in _iter_shard_paths(model_path):
        try:
            with safe_open(src_path, framework="pt", device="cpu") as handle:
                for key in handle.keys():
                    if key.startswith(VISUAL_PREFIX):
                        visual_state[key] = handle.get_tensor(key)
        except Exception as err:  # pylint: disable=broad-except
            get_logger().debug("Skip %s when scanning vision weights: %s", src_path, err)
    return visual_state


def save_rotated_norm(model_path, weight_map, global_rotation: torch.Tensor, save_directory: str) -> None:
    norm_key = next(
        (key for key in iter_checkpoint_keys("model.language_model.norm.weight") if key in weight_map),
        None,
    )
    if norm_key is None:
        raise InvalidModelError("model.language_model.norm.weight is not found in the original checkpoint.")

    weight_path = get_valid_read_path(
        os.path.join(model_path, weight_map[norm_key]),
        extensions="safetensors",
        size_max=MAX_READ_FILE_SIZE_32G,
    )
    with safe_open(weight_path, framework="pt", device="cpu") as shard:
        norm_weight = shard.get_tensor(norm_key)

    if norm_weight.dim() != 1:
        raise ValueError(f"Final norm weight must be 1D, got shape {norm_weight.shape}")
    original_dtype = norm_weight.dtype
    norm_weight = norm_weight.to(dtype=torch.float32).flatten()
    global_rotation = global_rotation.detach().to(device="cpu", dtype=torch.float32)
    hidden_size = norm_weight.shape[0]
    if global_rotation.shape != (hidden_size, hidden_size):
        raise ValueError(f"Global rotation must be ({hidden_size}, {hidden_size}), got {global_rotation.shape}")
    rot_weight = ((global_rotation.T * norm_weight) @ global_rotation).to(original_dtype)

    from safetensors.torch import save_file

    save_file({"rot.weight": rot_weight}, os.path.join(save_directory, "rot.safetensors"))

    description_path = os.path.join(save_directory, "quant_model_description.json")
    description_data = json_safe_load(description_path)
    description_data["is_rot_used"] = True
    json_safe_dump(description_data, description_path, indent=2)

    index_path = os.path.join(save_directory, "quant_model_weights.safetensors.index.json")
    index_data = json_safe_load(index_path)
    index_data["weight_map"]["rot.weight"] = "rot.safetensors"
    json_safe_dump(index_data, index_path, indent=2)


def dropped_checkpoint_keys(module: nn.Module, prefix: str, weight_map, consumed_scales) -> List[str]:
    consumed = set(consumed_scales)
    for name, _ in module.named_parameters():
        consumed.update(iter_checkpoint_keys(f"{prefix}.{name}"))
    # A checkpoint contains all EP shards. Only report missing keys owned by this rank.
    mlp = getattr(module, "mlp", None)
    remote = ()
    if getattr(mlp, "ep_size", 1) > 1:
        remote = tuple(f"{prefix}.mlp.experts.{idx}." for idx, expert in enumerate(mlp.experts) if expert is None)
    return sorted(
        key for key in weight_map if key.startswith(f"{prefix}.") and key not in consumed and not key.startswith(remote)
    )
