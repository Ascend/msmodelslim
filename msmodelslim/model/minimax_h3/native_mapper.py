#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
Copyright (c) 2026 Huawei Technologies Co., Ltd.
msmodelslim is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:
        http://license.coscl.org.cn/MulanPSL2
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.

"""

# Native MiniMax-H3 weight mapping utilities.

import json
import os
import re
import shutil
from collections.abc import Iterable
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

# 权重映射原语已拆分到 native_mapper_ops；此处转出以保持既有导入路径可用。
from .native_mapper_ops import (
    BLOCK_SIZE,
    DIT_HEAD_DIM,
    DIT_NUM_HEADS,
    VAE_HEAD_DIM,
    VAE_NUM_HEADS,
    dequant,
    dequant_mxfp4,
    dequant_mxfp8,
    fc1_native,
    interleave_qkv,
    interleave_qkv_hd,
    load_quant_component,
    log,
    map_dit,
    map_video_vae,
    pack_int4_rows,
    strip_model,
    unpack_int4_rows,
)

__all__ = [
    "BEST_PRACTICE_YAML",
    "BLOCK_SIZE",
    "COMPONENTS",
    "COMPONENT_DESTINATIONS",
    "DIT_HEAD_DIM",
    "DIT_NUM_HEADS",
    "LEGACY_BEST_PRACTICE_YAML",
    "NATIVE_DIRS",
    "NATIVE_SUBDIR",
    "QUANT_DIRS",
    "SHARD_SIZE",
    "VAE_HEAD_DIM",
    "VAE_NUM_HEADS",
    "MiniMaxH3NativeWeightMapper",
    "backfill_native_only",
    "build_native_replacement_tree",
    "convert_component",
    "dequant",
    "dequant_mxfp4",
    "dequant_mxfp8",
    "fc1_native",
    "interleave_qkv",
    "interleave_qkv_hd",
    "load_quant_component",
    "log",
    "map_dit",
    "map_video_vae",
    "native_keys",
    "native_paths",
    "pack_int4_rows",
    "preserve_vae_remote_runtime",
    "safe_open_read_all",
    "strip_model",
    "unpack_int4_rows",
    "verify_keys",
    "write_component",
    "write_quant_metadata",
]

# ---------------- Native weight mapping ----------------
SHARD_SIZE = 4 * 1024**3  # ~4 GiB per output shard
# 组件: map 名 -> (输出/native 目录名, native index 文件, 是否单文件)
COMPONENTS = {
    "fl2va": ("transformer", "model.safetensors.index.json", False),
    "ref2va": ("transformer_ref", "model.safetensors.index.json", False),
    "video_vae": ("video_vae", "model.safetensors", True),
    "audio_vae": ("audio_vae", "model.safetensors", True),
    "text_encoder": ("text_encoder", "model.safetensors.index.json", False),
}


def _resolve_quant_dir(quant_root: Path, name: str) -> Path:
    """Resolve a component output directory across bundle and expert layouts."""
    component_dir = quant_root / QUANT_DIRS[name]
    expert_dir = quant_root / name
    if (quant_root / "quant_model_weights.safetensors.index.json").is_file():
        return quant_root
    if (component_dir / "quant_model_weights.safetensors.index.json").is_file():
        return component_dir
    if (expert_dir / "quant_model_weights.safetensors.index.json").is_file():
        return expert_dir
    return component_dir


def _resolve_component(model_type: str, model_path: Path) -> str:
    """Resolve a MiniMax-H3 component from model type and component path."""
    normalized = model_type.lower().replace("-", "_").replace(" ", "_")
    path_text = str(model_path).lower().replace("\\", "/")
    if "text_encoder" in path_text or "text_encoder" in normalized:
        return "text_encoder"
    if "ref2va" in normalized or "ref2va" in path_text:
        return "ref2va"
    if "video_vae" in normalized or "videovae" in normalized or "video_vae" in path_text:
        return "video_vae"
    if "audio_vae" in normalized or "audiovae" in normalized or "audio_vae" in path_text:
        return "audio_vae"
    return "fl2va"


def _ascendv1_native_postprocess(adapter, save_directory: str) -> None:
    """Convert one component output to the native MiniMax-H3 deployment layout."""
    component = _resolve_component(adapter.model_type, Path(adapter.model_path))
    save_path = Path(save_directory)
    component_dir_name = QUANT_DIRS[component]
    quant_root = save_path
    if save_path.name == component_dir_name:
        quant_root = save_path.parent
    elif not (quant_root / "quant_model_weights.safetensors.index.json").is_file():
        quant_root = save_path / component_dir_name
    model_parent = Path(adapter.model_path).parent
    native_candidates = {
        "fl2va": [model_parent / "FL2VA", model_parent],
        "ref2va": [model_parent / "Ref2VA", model_parent],
        "video_vae": [model_parent / "FL2VA", model_parent],
        "audio_vae": [model_parent / "FL2VA", model_parent],
    }
    native_expected_paths = {
        "fl2va": "transformer/model.safetensors.index.json",
        "ref2va": "transformer/model.safetensors.index.json",
        "video_vae": "video_vae/source/model.safetensors",
        "audio_vae": "audio_vae/model.safetensors",
    }
    native_root = next(
        (
            candidate
            for candidate in native_candidates[component]
            if (candidate / native_expected_paths[component]).is_file()
        ),
        native_candidates[component][0],
    )
    native_output = quant_root / "native"
    convert_component(
        name=component,
        quant_root=quant_root,
        native_root=native_root,
        out_root=native_output,
        dequant_mode=False,
    )
    backfill_native_only(
        out_root=native_output,
        native_root=native_root,
        components=[component],
    )
    if not verify_keys(
        out_root=native_output,
        native_root=native_root,
        components=[component],
        dequant_mode=False,
    ):
        raise ValueError(f"MiniMax-H3 native mapping verification failed for {component}")


# video_vae/audio_vae 的 native 源在各自子目录下
NATIVE_SUBDIR = {"video_vae": "source"}
# 输出目录名 -> native 子目录名（当二者不同时覆盖；ref2va 输出到 transformer_ref，native 源是 transformer）
NATIVE_DIRS = {"ref2va": "transformer"}
# 组件 -> 量化子目录 与 best-practice yaml 名
QUANT_DIRS = {
    "fl2va": "minimax_h3_fl2va",
    "ref2va": "minimax_h3_ref2va",
    "video_vae": "minimax_h3_video_vae",
    "audio_vae": "minimax_h3_audio_vae",
    "text_encoder": "minimax_h3_text_encoder",
}
BEST_PRACTICE_YAML = {
    "fl2va": "minimax_h3_best_practice.yaml",
    "ref2va": "minimax_h3_best_practice.yaml",
    "video_vae": "minimax_h3_video_vae_best_practice.yaml",
    "audio_vae": "minimax_h3_audio_vae_best_practice.yaml",
    "text_encoder": "minimax_h3_text_encoder_best_practice.yaml",
}
LEGACY_BEST_PRACTICE_YAML = {
    "fl2va": "MiniMax-H3-FL2VA_best_practice.yaml",
    "ref2va": "MiniMax-H3-Ref2VA_best_practice.yaml",
    "video_vae": "MiniMax-H3-VideoVAE_best_practice.yaml",
    "audio_vae": "MiniMax-H3-AudioVAE_best_practice.yaml",
    "text_encoder": "MiniMax-H3-TextEncoder_best_practice.yaml",
}
# 量化组件转换后需要同步替换的 native 目标目录；VAE 同时服务 FL2VA/Ref2VA。
COMPONENT_DESTINATIONS = {
    "fl2va": ("FL2VA", ["FL2VA/transformer"]),
    "ref2va": ("Ref2VA", ["Ref2VA/transformer"]),
    "video_vae": ("FL2VA", ["FL2VA/video_vae", "Ref2VA/video_vae"]),
    "audio_vae": ("FL2VA", ["FL2VA/audio_vae", "Ref2VA/audio_vae"]),
}


# ----------------------------------------------------------------------------- 写 shard
def write_component(out_dir: Path, tensors: dict, prefix_shard="model", shard_size: int | None = SHARD_SIZE) -> str:
    """写分片；shard_size=None 表示单文件组件不拆分（video_vae/audio_vae native 为单 model.safetensors）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    # 清理上次运行残留的同前缀分片/索引，避免旧文件干扰
    for stale in out_dir.glob(f"{prefix_shard}-*.safetensors"):
        stale.unlink(missing_ok=True)
    (out_dir / f"{prefix_shard}.safetensors.index.json").unlink(missing_ok=True)
    keys = sorted(tensors)
    weight_map = {}
    shards = []
    idx = 0
    acc = {}
    acc_bytes = 0
    for key in keys:
        t = tensors[key]
        acc_bytes += t.numel() * t.element_size()
        acc[key] = t
        if shard_size is not None and acc_bytes >= shard_size:
            idx += 1
            shard = f"{prefix_shard}-{idx:05d}-of-XXXXXX.safetensors"
            shards.append(shard)
            for k in acc:
                weight_map[k] = shard
            save_file(acc, out_dir / shard)
            acc = {}
            acc_bytes = 0
    if acc:
        idx += 1
        shard = f"{prefix_shard}-{idx:05d}-of-XXXXXX.safetensors"
        shards.append(shard)
        for k in acc:
            weight_map[k] = shard
        save_file(acc, out_dir / shard)
    total = len(shards)
    for i, s in enumerate(shards):
        new = s.replace("XXXXXX", f"{total:06d}")
        if new != s:
            (out_dir / s).rename(out_dir / new)
            for k, v in weight_map.items():
                if v == s:
                    weight_map[k] = new
            shards[i] = new
    index = {
        "metadata": {"total_size": sum(tensors[k].numel() * tensors[k].element_size() for k in keys)},
        "weight_map": weight_map,
    }
    (out_dir / f"{prefix_shard}.safetensors.index.json").write_text(json.dumps(index, indent=2))
    return f"{len(keys)} keys / {total} shards"


def safe_open_read_all(path: Path) -> dict:
    with safe_open(path, framework="pt") as f:
        return {k: f.get_tensor(k) for k in f.keys()}


def _map_quant_description_key(name: str, key: str, source_to_native: dict[str, str]) -> str:
    """Map quant metadata keys without discarding non-weight entries such as FA3."""
    if key in source_to_native:
        return source_to_native[key]
    if key.endswith("_scale") and key[:-6] in source_to_native:
        return source_to_native[key[:-6]] + "_scale"

    if key.startswith("fa_layer_states/"):
        layer_key = key.removeprefix("fa_layer_states/")
        return f"fa_layer_states/{_map_quant_description_key(name, layer_key, source_to_native)}"

    if name in {"fl2va", "ref2va"}:
        mapped_key = re.sub(
            r"^token_refiner\.refiner_blocks\.(\d+)\.attn\.to_[qkv]\.(weight(?:_scale)?|bias)$",
            r"token_refiner.blocks.\1.attn.qkv_proj.\2",
            key,
        )
        mapped_key = re.sub(
            r"^token_refiner\.refiner_blocks\.(\d+)\.ff\.net\.0\.proj\.(weight(?:_scale)?|bias)$",
            r"token_refiner.blocks.\1.mlp.fc1.\2",
            mapped_key,
        )
        mapped_key = re.sub(r"^transformer_blocks\.(\d+)\.", r"blocks.\1.", mapped_key)
        mapped_key = re.sub(
            r"^blocks\.(\d+)\.attn\.to_[qkv]\.(weight(?:_scale)?|bias)$",
            r"blocks.\1.attn.qkv_proj.\2",
            mapped_key,
        )
        return re.sub(
            r"^blocks\.(\d+)\.ff\.net\.0\.proj\.(weight(?:_scale)?|bias)$",
            r"blocks.\1.mlp.fc1.\2",
            mapped_key,
        )
    if name == "audio_vae":
        return key.removeprefix("model.")
    if name == "video_vae":
        mapped_key = re.sub(
            r"^decoder\.transformer_blocks\.(\d+)\.attn\.to_[qkv]\.(weight(?:_scale)?|bias)$",
            r"decoder.transformer_blocks.\1.attn.to_qkv.\2",
            key,
        )
        return re.sub(
            r"^decoder\.transformer_blocks\.(\d+)\.ff\.net\.0\.proj\.(weight(?:_scale)?|bias)$",
            r"decoder.transformer_blocks.\1.ff.w1.\2",
            mapped_key,
        )
    return key


# ----------------------------------------------------------------------------- 量化元数据（键对齐到映射后 native）
def write_quant_metadata(name: str, quant_root: Path, out_dir: Path, nat: dict, prov: dict, dequant_mode: bool) -> None:
    """把量化检查点的 config/best-practice/索引/键描述写入映射输出，键对齐 native。

    * config.json / <best_practice>.yaml：原样复制（不含权重键）。
    * quant_model_weights.safetensors.index.json：native 键 -> 实际输出分片（复用映射输出的 index）。
    * quant_model_description.json：native 键 -> 量化类型；源来自 prov（native->量化键），
      无源的（mask_token/filter/rope.inv_freq 等 native-only 回填键）标为 FLOAT。
    """
    quant_dir = _resolve_quant_dir(quant_root, name)
    for fname in ("config.json", BEST_PRACTICE_YAML[name]):
        src = quant_dir / fname
        if not src.exists():
            src = quant_dir / LEGACY_BEST_PRACTICE_YAML[name]
        if src.exists():
            shutil.copyfile(src, out_dir / fname)

    (out_dir / "quant_model_weights.safetensors.index.json").unlink(missing_ok=True)

    if dequant_mode:
        return
    desc_path = quant_dir / "quant_model_description.json"
    if desc_path.exists():
        desc = json.loads(desc_path.read_text())
        source_to_native = {source_key: native_key for native_key, source_key in prov.items()}
        native_desc = {
            _map_quant_description_key(name, source_key, source_to_native): value for source_key, value in desc.items()
        }
        native_desc = {
            key: value
            for key, value in native_desc.items()
            if key in nat
            or key.startswith("fa_layer_states/")
            or not key.endswith((".weight", ".bias", ".weight_scale", ".weight_dual_scale", ".weight_offset"))
        }
        for native_key in sorted(nat):
            native_desc.setdefault(native_key, "FLOAT")
        (out_dir / "quant_model_description.json").write_text(json.dumps(native_desc, indent=2))


def preserve_vae_remote_runtime(name: str, native_root: Path, out_dir: Path) -> str:
    """保留 VAE wrapper 的 remote-code 与配置，并返回唯一权重分片名。"""
    native_dir = native_root / name
    for src in native_dir.glob("*.py"):
        shutil.copyfile(src, out_dir / src.name)
        text = src.read_text(encoding="utf-8")
        if "model.load_state_dict(state_dict, strict=True)" in text:
            text = text.replace(
                "model.load_state_dict(state_dict, strict=True)",
                "model.load_state_dict(state_dict, strict=False)",
            )
            (out_dir / src.name).write_text(text, encoding="utf-8")
    shutil.copyfile(native_dir / "config.json", out_dir / "config.json")

    # 以 index 为准解析当前写入的唯一分片，避免上一轮残留的旧分片干扰
    index = json.loads((out_dir / "model.safetensors.index.json").read_text())
    shard_names = sorted(set(index["weight_map"].values()))
    shards = [out_dir / s for s in shard_names]
    if len(shards) != 1:
        raise ValueError(f"{name} requires exactly one output shard, got {len(shards)}")
    for stale in out_dir.glob("model-*.safetensors"):
        if stale.name not in shard_names:
            stale.unlink(missing_ok=True)

    if name == "video_vae":
        source_dir = native_dir / "source"
        out_source_dir = out_dir / "source"
        out_source_dir.mkdir(exist_ok=True)
        shutil.copyfile(source_dir / "config.json", out_source_dir / "config.json")
        target = out_source_dir / "model.safetensors"
        target.unlink(missing_ok=True)
        target.symlink_to(f"../{shards[0].name}")
    elif name == "audio_vae":
        for filename in ("config.yaml", "metadata.json"):
            src = native_dir / filename
            if src.is_file():
                shutil.copyfile(src, out_dir / filename)
        (out_dir / "model.safetensors").unlink(missing_ok=True)
    return shards[0].name


def _rewrite_vae_index_paths(out_dir: Path, weight_path: str) -> None:
    for filename in ("model.safetensors.index.json", "quant_model_weights.safetensors.index.json"):
        path = out_dir / filename
        if not path.is_file():
            continue
        index = json.loads(path.read_text())
        weight_map = index.get("weight_map", {})
        if not weight_map:
            continue
        index["weight_map"] = {key: weight_path for key in weight_map}
        path.write_text(json.dumps(index, indent=2))


def _copy_path(source: Path, target: Path) -> None:
    source = Path(source)
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)
    if source.is_symlink():
        link_target = Path(os.readlink(source))
        if link_target.is_absolute():
            target.symlink_to(link_target)
        else:
            resolved_target = (source.parent / link_target).resolve()
            target.symlink_to(os.path.relpath(resolved_target, target.parent.resolve()))
        return
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _remove_path(path: Path) -> None:
    """安全删除文件、目录或符号链接；符号链接只删除链接本身。"""
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def _clone_tree(source_root: Path, target_root: Path) -> None:
    if source_root.resolve() == target_root.resolve():
        raise ValueError("source and target model roots must be different")
    for source_dir, dir_names, file_names in os.walk(source_root):
        source_dir = Path(source_dir)
        relative_dir = source_dir.relative_to(source_root)
        target_dir = target_root / relative_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        for dir_name in dir_names:
            (target_dir / dir_name).mkdir(exist_ok=True)
        for file_name in file_names:
            _copy_path(source_dir / file_name, target_dir / file_name)


def _clear_directory(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _replace_weights_preserving_layout(
    source_dir: Path,
    quant_dir: Path,
    out_dir: Path,
    quant_prefix: str,
    output_prefix: str,
) -> None:
    _clear_directory(out_dir)
    for path in source_dir.rglob("*"):
        if path.is_file() and path.suffix != ".safetensors" and path.name != f"{output_prefix}.safetensors.index.json":
            relative_path = path.relative_to(source_dir)
            _copy_path(path, out_dir / relative_path)

    quant_index_path = quant_dir / f"{quant_prefix}.safetensors.index.json"
    quant_index = json.loads(quant_index_path.read_text())
    quant_weight_map = quant_index.get("weight_map", {})

    def put_quant_tensor(output_tensors: dict, tensor_key: str) -> None:
        """写入量化主键，并同步写入伴生的 _scale 键（如果存在）。"""
        with safe_open(quant_dir / quant_weight_map[tensor_key], framework="pt") as quant_file:
            output_tensors[tensor_key] = quant_file.get_tensor(tensor_key)
        scale_key = f"{tensor_key}_scale"
        if scale_key in quant_weight_map:
            with safe_open(quant_dir / quant_weight_map[scale_key], framework="pt") as quant_file:
                output_tensors[scale_key] = quant_file.get_tensor(scale_key)

    source_index_path = source_dir / f"{output_prefix}.safetensors.index.json"

    if source_index_path.exists():
        source_index = json.loads(source_index_path.read_text())
        source_weight_map = source_index.get("weight_map", {})
        output_weight_map = {}
        output_total_size = 0
        for shard in sorted(set(source_weight_map.values())):
            output_tensors = {}
            for key, source_shard in source_weight_map.items():
                if source_shard != shard:
                    continue
                if key in quant_weight_map:
                    put_quant_tensor(output_tensors, key)
                else:
                    with safe_open(source_dir / source_shard, framework="pt") as source_file:
                        output_tensors[key] = source_file.get_tensor(key)
            save_file(output_tensors, out_dir / shard)
            for key, tensor in output_tensors.items():
                output_weight_map[key] = shard
                output_total_size += tensor.numel() * tensor.element_size()
        output_metadata = dict(source_index.get("metadata", {}))
        output_metadata["total_size"] = output_total_size
        output_index = {"metadata": output_metadata, "weight_map": output_weight_map}
        (out_dir / source_index_path.name).write_text(json.dumps(output_index, indent=2))
        return

    source_weight_path = source_dir / f"{output_prefix}.safetensors"
    output_tensors = {}
    with safe_open(source_weight_path, framework="pt") as source_file:
        for key in source_file.keys():
            if key in quant_weight_map:
                put_quant_tensor(output_tensors, key)
            else:
                output_tensors[key] = source_file.get_tensor(key)
    save_file(output_tensors, out_dir / source_weight_path.name)


def _copy_native_weights(mapped_dir: Path, out_dir: Path) -> None:
    _clear_directory(out_dir)
    shutil.copytree(
        mapped_dir,
        out_dir,
        symlinks=True,
        dirs_exist_ok=True,
        copy_function=_copy_path,
    )


def build_native_replacement_tree(
    source_root: Path,
    quant_root: Path,
    dequant_mode: bool = False,
    components: Iterable[str] | None = None,
) -> None:
    """Build a tree matching source_root and replace supported component weights in-place."""
    source_root = source_root.resolve()
    quant_root = quant_root.resolve()
    selected_components = set(components) if components is not None else set(QUANT_DIRS)
    unknown_components = selected_components - set(QUANT_DIRS)
    if unknown_components:
        raise ValueError(f"Unknown MiniMax-H3 native replacement components: {sorted(unknown_components)}")
    if not selected_components:
        raise ValueError("MiniMax-H3 native replacement requires at least one component")

    staging_root = quant_root / ".mapped_native_staging"
    _remove_path(staging_root)
    staging_root.mkdir(parents=True)

    # Map every quantized expert to staging before cloning the native tree. Expert
    # output directories can share names with native directories (audio_vae), so
    # cloning or cleaning first would destroy quantization inputs.
    ordered_components = [name for name in QUANT_DIRS if name in selected_components]
    for name in ordered_components:
        source_name, destinations = COMPONENT_DESTINATIONS.get(name, (None, []))
        if source_name is None:
            continue
        convert_component(name, quant_root, source_root / source_name, staging_root, dequant_mode)

    log("  WARNING: saving the complete native model tree to disk may take a long time; please wait...")
    replacement_dirs = [
        "transformer",
        "transformer_ref",
        "vae",
        "audio_vae",
        "FL2VA/transformer",
        "FL2VA/video_vae",
        "FL2VA/audio_vae",
        "Ref2VA/transformer",
        "Ref2VA/video_vae",
        "Ref2VA/audio_vae",
    ]
    for relative_dir in replacement_dirs:
        _remove_path(quant_root / relative_dir)
    _clone_tree(source_root, quant_root)

    for name in ordered_components:
        source_name, destinations = COMPONENT_DESTINATIONS.get(name, (None, []))
        if source_name is None:
            continue
        mapped_dir = staging_root / COMPONENTS[name][0]
        for relative_destination in destinations:
            _copy_native_weights(mapped_dir, quant_root / relative_destination)

    shutil.rmtree(staging_root)
    # 顶层组件名目录可能是量化服务按 expert 名输出的目录；若源树存在同名 native
    # 模块（如 audio_vae），克隆已恢复它，不能删。
    quant_output_names = [name for name in selected_components if not (source_root / name).is_dir()]
    for path_name in (
        *(QUANT_DIRS[name] for name in selected_components),
        *quant_output_names,
        "native",
        *(f"{QUANT_DIRS[name]}.yaml" for name in selected_components),
    ):
        _remove_path(quant_root / path_name)


# ----------------------------------------------------------------------------- 各组件转换
def _append_dit_rope_inv_freq(native_root: Path, native_tensors: dict) -> None:
    """从 native DiT 分片补回 rope.inv_freq；该键不参与量化，但推理必需。"""
    index_path = native_root / "transformer" / "model.safetensors.index.json"
    weight_map = json.loads(index_path.read_text())["weight_map"]
    if "rope.inv_freq" not in weight_map:
        return
    shard_path = native_root / "transformer" / weight_map["rope.inv_freq"]
    with safe_open(shard_path, framework="pt") as native_file:
        native_tensors["rope.inv_freq"] = native_file.get_tensor("rope.inv_freq")


def convert_component(name: str, quant_root: Path, native_root: Path, out_root: Path, dequant_mode: bool) -> None:
    out_dir_name, _index_name, _single = COMPONENTS[name]
    quant_dir = _resolve_quant_dir(quant_root, name)
    if name == "fl2va":
        q = load_quant_component(quant_dir, dequant_mode, "DiT")
        nat, prov = map_dit(q)
        _append_dit_rope_inv_freq(native_root, nat)
    elif name == "ref2va":
        q = load_quant_component(quant_dir, dequant_mode, "Ref2VA")
        nat, prov = map_dit(q)
        _append_dit_rope_inv_freq(native_root, nat)
    elif name == "video_vae":
        q = load_quant_component(quant_dir, dequant_mode, "video_vae")
        nat, prov = map_video_vae(q)
        with safe_open(native_root / "video_vae" / "source" / "model.safetensors", framework="pt") as f:
            if "decoder.mask_token" in f.keys():
                nat["decoder.mask_token"] = f.get_tensor("decoder.mask_token")
    elif name == "audio_vae":
        q = load_quant_component(quant_dir, dequant_mode, "audio_vae")
        nat, prov = strip_model(q, audio=True)
        with safe_open(native_root / "audio_vae" / "model.safetensors", framework="pt") as f:
            for k in f.keys():
                if k.endswith(".filter") and k not in nat:
                    nat[k] = f.get_tensor(k)
            # 原生 audio 注意力用 zero_k_bias 占 K 槽位(全 0)，量化 diffusers 结构不含此键；
            # 需从原生读回并入主分片，否则 native 推理缺键。不写入 prov => 元数据标记 FLOAT。
            if "pre_block.attn.zero_k_bias" in f.keys() and "pre_block.attn.zero_k_bias" not in nat:
                nat["pre_block.attn.zero_k_bias"] = f.get_tensor("pre_block.attn.zero_k_bias")
    else:  # text_encoder: 键名 1:1
        q = load_quant_component(quant_dir, dequant_mode, "text_encoder")
        nat = q
        prov = {k: k for k in q}

    out_dir = out_root / out_dir_name
    log(f"  [{name}] writing native {out_dir_name} ({'float' if dequant_mode else 'quantized'})...")
    info = write_component(out_dir, nat, shard_size=None if _single else SHARD_SIZE)
    log(f"  [{name}] done: {info}")
    write_quant_metadata(name, quant_root, out_dir, nat, prov, dequant_mode)
    if name in ("video_vae", "audio_vae"):
        shard_name = preserve_vae_remote_runtime(name, native_root, out_dir)
        _rewrite_vae_index_paths(out_dir, shard_name)


# ----------------------------------------------------------------------------- 回填 native-only
def native_paths(native_root: Path, name: str):
    out_dir_name, nidx, single = COMPONENTS[name]
    native_dir = NATIVE_DIRS.get(name, out_dir_name)
    base = native_root / native_dir / NATIVE_SUBDIR[name] if name in NATIVE_SUBDIR else native_root / native_dir
    return base, nidx, single


def native_keys(native_root: Path, name: str) -> set:
    base, nidx, single = native_paths(native_root, name)
    if single:
        with safe_open(base / nidx, framework="pt") as f:
            return set(f.keys())
    return set(json.loads((base / nidx).read_text())["weight_map"])


def backfill_native_only(out_root: Path, native_root: Path, components: list[str]) -> None:
    for name in components:
        out_dir_name, _, _ = COMPONENTS[name]
        out_dir = out_root / out_dir_name
        index_path = out_dir / "model.safetensors.index.json"
        if not index_path.exists():
            log(f"[{name}] skip backfill (no output)")
            continue
        wm = json.loads(index_path.read_text())["weight_map"]
        missing = native_keys(native_root, name) - set(wm)
        if not missing:
            log(f"[{name}] no native-only keys to backfill")
            continue
        base, nidx, single = native_paths(native_root, name)
        log(f"[{name}] backfilling {len(missing)} native-only keys: {sorted(missing)}")
        # 并入最小的输出主分片，避免额外生成 model-aux.safetensors。
        out_shards = sorted({wm[k] for k in wm})
        if not out_shards:
            log(f"[{name}] skip backfill (no output shards)")
            continue
        target = min(out_shards, key=lambda shard, output_dir=out_dir: (output_dir / shard).stat().st_size)
        merged = safe_open_read_all(out_dir / target)
        for k in sorted(missing):
            shard = nidx if single else json.loads((base / nidx).read_text())["weight_map"][k]
            with safe_open(base / shard, framework="pt") as f:
                merged[k] = f.get_tensor(k)
        save_file(merged, out_dir / target)
        for k in missing:
            wm[k] = target
        index = json.loads(index_path.read_text())
        index["weight_map"] = wm
        index_path.write_text(json.dumps(index, indent=2))
        log(f"[{name}] backfill done")


# ----------------------------------------------------------------------------- 键名校验
_QKV_SPLIT_RE = re.compile(r"^(blocks\.\d+\.attn\.)([qkv])_proj(\..*)?$")


def _normalize_qkv_keys(keys: set) -> set:
    """把 q/k/v_proj 拆分键归一化为 qkv_proj 等价键，用于与 native 源键集对比。"""
    out = set()
    for k in keys:
        m = _QKV_SPLIT_RE.match(k)
        if m:
            out.add(f"{m.group(1)}qkv_proj{m.group(3) or ''}")
        else:
            out.add(k)
    return out


def verify_keys(out_root: Path, native_root: Path, components: list[str], dequant_mode: bool) -> bool:
    ok = True
    for name in components:
        out_dir_name, _, _ = COMPONENTS[name]
        comp_dir = out_root / out_dir_name
        out_wm = json.loads((comp_dir / "model.safetensors.index.json").read_text())["weight_map"]
        nat = native_keys(native_root, name)
        norm = _normalize_qkv_keys(set(out_wm))
        miss = sorted(nat - norm)
        extra = sorted(norm - nat)
        split_keys = [k for k in out_wm if _QKV_SPLIT_RE.match(k)]
        if split_keys:
            missing_parts = []
            for head in sorted({m.group(1) for k in split_keys if (m := _QKV_SPLIT_RE.match(k))}):
                for part in ("q", "k", "v"):
                    if f"{head}{part}_proj.weight" not in out_wm:
                        missing_parts.append(f"{head}{part}_proj.weight")
            if missing_parts:
                log(f"[{name}] q/k/v_proj 拆分键不完整: {missing_parts[:6]}")
                ok = False
        non_scale = [
            k for k in extra if not (k.endswith("_scale") or k.endswith("_offset") or k.endswith(".scale_bias"))
        ]
        if dequant_mode:
            bad_extra = extra  # float 模式不允许多余键
        else:
            bad_extra = non_scale
        log(f"[{name}] output={len(out_wm)} native={len(nat)} missing={len(miss)} extra={len(extra)}")
        if miss:
            log(f"   MISSING: {miss[:10]}")
            ok = False
        if bad_extra:
            log(f"   EXTRA(异常): {bad_extra[:10]}")
            ok = False
        else:
            log(f"   extra 均 {'无(float)' if dequant_mode else '为 *_scale/*_offset/*_scale_bias 量化键'}，符合预期")
    return ok


# ----------------------------------------------------------------------------- 入口


class MiniMaxH3NativeWeightMapper:
    """Native FL2VA weight mapping API integrated into the unified adapter."""

    @staticmethod
    def dequant(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return dequant(weight, scale)

    @staticmethod
    def load_quant_component(quant_dir: Path, dequant_mode: bool, name: str) -> dict:
        return load_quant_component(quant_dir, dequant_mode, name)

    @staticmethod
    def map_dit(weights: dict) -> tuple:
        return map_dit(weights)

    @staticmethod
    def strip_model(weights: dict, audio: bool = False) -> tuple:
        return strip_model(weights, audio)

    @staticmethod
    def map_video_vae(weights: dict) -> tuple:
        return map_video_vae(weights)

    @staticmethod
    def convert_component(
        name: str,
        quant_root: Path,
        native_root: Path,
        out_root: Path,
        dequant_mode: bool,
    ) -> None:
        convert_component(name, quant_root, native_root, out_root, dequant_mode)

    @staticmethod
    def backfill_native_only(
        out_root: Path,
        native_root: Path,
        components: list[str],
    ) -> None:
        backfill_native_only(out_root, native_root, components)

    @staticmethod
    def verify_keys(
        out_root: Path,
        native_root: Path,
        components: list[str],
        dequant_mode: bool,
    ) -> bool:
        return verify_keys(out_root, native_root, components, dequant_mode)
