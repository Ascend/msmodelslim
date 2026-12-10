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

DSpark draft-head export for MiniMax-M3.1.

The DSpark draft head lives in ``dspark/*.safetensors`` (it is not part of the
main ``quant_model_weights`` index and the transformers model does not run it).
The draft is exported as a float BF16 artifact without any QuaRot rotation:
only the backbone is rotated, the draft keeps the original basis.
"""

import os
from pathlib import Path
from typing import Any, Optional

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from msmodelslim.utils.exception import UnsupportedError
from msmodelslim.utils.logging import get_logger
from msmodelslim.utils.security import (
    json_safe_dump,
    json_safe_load,
    safe_copy_file,
)

__all__ = [
    "export_dspark",
    "normalize_dspark_sidecars",
    "write_dspark_index",
]

DSPARK_DIR_NAME = "dspark"
DSPARK_INDEX_NAME = "model.safetensors.index.json"
_QUANTIZATION_CONFIG_KEYS = (
    "quantization_config",
    "compressed_tensors_config",
    "compression_config",
)
_QUANTIZATION_METADATA_KEYS = (
    "quant_method",
    "config_groups",
    "weight_block_size",
    "quantization_status",
)


def _dequantize_mxfp8_tensors(tensors: "dict[str, torch.Tensor]") -> None:
    """Dequantize MXFP8 (E4M3 weight + E8M0 scale per 1x32 block) to bf16 in place."""
    scale_inv_suffix = ".weight_scale_inv"
    block_size = 32
    for name in [key for key in tensors if key.endswith(scale_inv_suffix)]:
        weight_name = name[: -len(scale_inv_suffix)] + ".weight"
        weight = tensors.get(weight_name)
        scale = tensors.get(name)
        if weight is None or scale is None:
            tensors.pop(name, None)
            continue
        if weight.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
            tensors.pop(name, None)
            continue
        out_features, in_features = weight.shape
        blocks = in_features // block_size
        if in_features % block_size or tuple(scale.shape) != (out_features, blocks):
            raise UnsupportedError(
                f"MXFP8 tensor {weight_name} {tuple(weight.shape)} does not match its scale {tuple(scale.shape)}.",
                action="Please check the dspark checkpoint layout.",
            )
        if scale.dtype is not torch.uint8:
            raise UnsupportedError(
                f"MXFP8 scale {name} must be uint8 (E8M0), got {scale.dtype}.",
                action="Please check the dspark checkpoint layout.",
            )
        exponent = scale.to(torch.int16).to(torch.float32) - 127.0
        dequant = (
            weight.to(torch.float32).reshape(out_features, blocks, block_size) * torch.exp2(exponent).unsqueeze(-1)
        ).reshape(out_features, in_features)
        tensors[weight_name] = dequant.to(torch.bfloat16)
        del tensors[name]


def _strip_quantization_metadata(node: Any) -> None:
    """Remove source quantization metadata from a copied DSpark config."""
    if isinstance(node, list):
        for item in node:
            _strip_quantization_metadata(item)
        return
    if not isinstance(node, dict):
        return

    for key in _QUANTIZATION_CONFIG_KEYS:
        node.pop(key, None)
    if "quant_method" in node:
        for key in _QUANTIZATION_METADATA_KEYS:
            node.pop(key, None)
    for value in node.values():
        _strip_quantization_metadata(value)


def _set_config_dtype(node: Any, dtype_name: str) -> None:
    """Set every explicit config dtype field to the exported tensor dtype."""
    if isinstance(node, list):
        for item in node:
            _set_config_dtype(item, dtype_name)
        return
    if not isinstance(node, dict):
        return

    for key in ("torch_dtype", "dtype"):
        if key in node:
            node[key] = dtype_name
    for value in node.values():
        _set_config_dtype(value, dtype_name)


def normalize_dspark_sidecars(source_dir: Path, target_dir: Path) -> int:
    """Copy DSpark non-weight assets and make config.json match a BF16 export.

    The source config describes compressed-tensors MXFP8 weights, while this
    exporter writes dequantized BF16 tensors and removes ``weight_scale_inv``.
    Keep structural fields, strip the quantization block and rewrite dtype
    declarations. The stale source index is intentionally skipped; call
    :func:`write_dspark_index` after every output shard has been written.
    """
    source_dir = Path(source_dir)
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    for item in sorted(source_dir.iterdir()):
        if not item.is_file() or item.suffix == ".safetensors":
            continue
        if item.name == "config.json" or item.name.endswith(".index.json"):
            continue
        target_path = target_dir / item.name
        safe_copy_file(src_path=str(item), dest_path=str(target_path))
        os.chmod(target_path, int("600", 8))
        copied += 1

    source_config = source_dir / "config.json"
    if source_config.is_file():
        config_data = json_safe_load(str(source_config))
        if not isinstance(config_data, dict):
            raise UnsupportedError(
                f"DSpark config {source_config} is not a JSON object.",
                action="Please check the source dspark/config.json.",
            )
        _strip_quantization_metadata(config_data)
        _set_config_dtype(config_data, "bfloat16")
        config_data.setdefault("torch_dtype", "bfloat16")
        target_config = target_dir / "config.json"
        json_safe_dump(config_data, str(target_config), indent=2)
        os.chmod(target_config, int("600", 8))
        copied += 1

    return copied


def write_dspark_index(target_dir: Path) -> None:
    """Rebuild the DSpark index from the actual dequantized output shards."""
    target_dir = Path(target_dir)
    shards = sorted(target_dir.glob("*.safetensors"))
    if not shards:
        return

    weight_map: dict[str, str] = {}
    total_size = 0
    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key.endswith(".weight_scale_inv"):
                    raise UnsupportedError(
                        f"DSpark output still contains quantized sidecar {key}.",
                        action="Dequantize the MXFP8 tensor and remove its weight_scale_inv before writing the index.",
                    )
                if key in weight_map:
                    raise UnsupportedError(
                        f"Duplicate DSpark tensor {key} in {weight_map[key]} and {shard.name}.",
                        action="Please check the source DSpark index and shard contents.",
                    )
                tensor = handle.get_tensor(key)
                total_size += tensor.numel() * tensor.element_size()
                del tensor
                weight_map[key] = shard.name

    index_path = target_dir / DSPARK_INDEX_NAME
    json_safe_dump(
        {"metadata": {"total_size": total_size}, "weight_map": dict(sorted(weight_map.items()))},
        str(index_path),
        indent=2,
    )
    os.chmod(index_path, int("600", 8))


def export_dspark(model_path: str, save_directory: str) -> Optional[int]:
    """Copy ``<model_path>/dspark`` to the save directory as a BF16 artifact.

    The draft head is separate from the main index. Floating tensors are cast
    to BF16 and shards still in MXFP8 (``weight_scale_inv``) are dequantized on
    the fly.  The draft is intentionally **not** rotated: the QuaRot rotation
    only applies to the backbone, not to the DSpark draft.

    Returns the number of exported shards, or ``None`` when the model has no
    DSpark draft directory.
    """
    source_dir = Path(os.fspath(model_path)) / DSPARK_DIR_NAME
    if not source_dir.is_dir():
        return None
    shards = sorted(source_dir.glob("*.safetensors"))
    if not shards:
        return None

    target_dir = Path(os.fspath(save_directory)) / DSPARK_DIR_NAME
    target_dir.mkdir(parents=True, exist_ok=True)

    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            keys = list(handle.keys())
            metadata = handle.metadata()
            compressed = [key for key in keys if key.endswith(".weight_scale_inv")]
            tensors = {key: handle.get_tensor(key) for key in keys}
        if compressed:
            _dequantize_mxfp8_tensors(tensors)

        for key, tensor in list(tensors.items()):
            if tensor.is_floating_point():
                tensors[key] = tensor.to(torch.bfloat16)

        target_path = target_dir / shard.name
        save_file(tensors, str(target_path), metadata=metadata)
        os.chmod(target_path, int("600", 8))
        del tensors

    copied = normalize_dspark_sidecars(source_dir, target_dir)
    write_dspark_index(target_dir)
    get_logger().info(
        "DSpark draft head exported to %s without rotation (%d shard(s), %d sidecar file(s))",
        target_dir,
        len(shards),
        copied,
    )
    return len(shards)
