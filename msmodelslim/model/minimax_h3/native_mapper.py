# -*- coding: UTF-8 -*-

"""Native MiniMax-H3 weight mapping utilities."""

# pylint: disable=too-many-lines

import json
import math
import os
import re
import shutil
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

# ---------------- Native weight mapping ----------------
BLOCK_SIZE = 32
DIT_HEAD_DIM = 128
DIT_NUM_HEADS = 56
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


def log(msg: str) -> None:
    print(msg, flush=True)


# ----------------------------------------------------------------------------- dequant (float 模式)
def dequant_mxfp8(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """MXFP8 per-block dequant: weight=(o,i) fp8, scale=(o,ceil(i/32)) 共享指数。
    输入维可能不被 32 整除(如 4304)；msmodelslim 对最后一块补零，这里补到 nb*32 再裁回。
    """
    out_dim, in_dim = weight.shape
    num_blocks = scale.shape[1]
    padded = num_blocks * 32
    wp = weight
    if padded > in_dim:
        wp = torch.nn.functional.pad(weight, (0, padded - in_dim))
    exp = scale.to(torch.float32) - 127.0
    reshaped = wp.to(torch.float32).view(out_dim, num_blocks, 32)
    out = (reshaped * (2.0 ** exp.unsqueeze(-1))).view(out_dim, padded)
    return out[:, :in_dim].contiguous() if padded > in_dim else out


def dequant_mxfp4(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """MXFP4 per-block dequant(ceil_x): weight=uint8[o, i//2] 打包 2 个 E2M1 nibble，
    scale=uint8[o, i//32]。低 nibble=偶索引，高 nibble=奇索引。
    """
    out_dim, in2 = weight.shape
    w = weight.to(torch.int64)
    low = w & 0x0F
    high = (w >> 4) & 0x0F
    in_dim = in2 * 2
    nb = scale.shape[1]
    block = in_dim // nb
    e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32, device=weight.device)
    mag = torch.empty((out_dim, in_dim), dtype=torch.float32, device=weight.device)
    mag[:, 0::2] = e2m1[low & 0x7]
    mag[:, 1::2] = e2m1[high & 0x7]
    sign = torch.empty((out_dim, in_dim), dtype=torch.float32, device=weight.device)
    sign[:, 0::2] = ((low >> 3) & 1).to(torch.float32)
    sign[:, 1::2] = ((high >> 3) & 1).to(torch.float32)
    val = mag * (1 - 2 * sign)
    exp = scale.to(torch.float32) - 127.0
    return (val.view(out_dim, nb, block) * (2.0 ** exp.unsqueeze(-1))).view(out_dim, in_dim)


def dequant(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    if scale is None:
        return weight
    nb = scale.shape[-1]
    if weight.ndim == 2 and math.ceil(weight.shape[1] / 32) == nb:
        return dequant_mxfp8(weight, scale)
    if weight.ndim == 2 and math.ceil((weight.shape[1] * 2) / 32) == nb:
        return dequant_mxfp4(weight, scale)
    raise ValueError(f"cannot infer quant format for weight {tuple(weight.shape)} scale {tuple(scale.shape)}")


# ----------------------------------------------------------------------------- 加载（保留量化 / 反量化）
def load_quant_component(quant_dir: Path, dequant_mode: bool, name: str) -> dict:
    index = json.loads((quant_dir / "quant_model_weights.safetensors.index.json").read_text())["weight_map"]
    groups = defaultdict(list)
    for key, shard in index.items():
        groups[shard].append(key)
    raw: dict = {}
    for shard in sorted(groups):
        with safe_open(quant_dir / shard, framework="pt") as f:
            for key in groups[shard]:
                raw[key] = f.get_tensor(key)
    if not dequant_mode:
        log(f"  [{name}] loaded {len(raw)} tensors from {len(groups)} shards (quantized, kept as-is)")
        return raw
    # float 模式: 分离 *_scale, 反量化 weight, 丢弃 scale 键
    scale_map = {k[:-6]: t for k, t in raw.items() if k.endswith("_scale")}
    out = {}
    for key, t in raw.items():
        if key.endswith("_scale"):
            continue
        out[key] = dequant(t, scale_map.get(key)).detach().float().cpu().contiguous()
    log(f"  [{name}] loaded {len(out)} tensors (dequantized to float, {len(scale_map)} scales dropped)")
    return out


# ----------------------------------------------------------------------------- DiT 映射（weight+scale 同变换）
def interleave_qkv(cat: torch.Tensor) -> torch.Tensor:
    """DiT qkv 交错：cat=[all_q; all_k; all_v] -> native [q_h,k_h,v_h]（行置换）。"""
    return interleave_qkv_hd(cat, DIT_HEAD_DIM, DIT_NUM_HEADS)


def interleave_qkv_hd(cat: torch.Tensor, hd: int, nh: int) -> torch.Tensor:
    """通用 qkv 交错：cat=[all_q; all_k; all_v] -> native [q_h,k_h,v_h]（行置换）。
    hd 为单头维度，nh 为头数。video_vae 用 (64, 32)，DiT 用 (128, 56)。
    """
    out = torch.empty_like(cat)
    for h in range(nh):
        base = h * 3 * hd
        for t, src_b in enumerate((0, 1, 2)):
            lo_n = base + t * hd
            lo_c = (src_b * nh + h) * hd
            out[lo_n : lo_n + hd] = cat[lo_c : lo_c + hd]
    return out


def fc1_native(proj: torch.Tensor) -> torch.Tensor:
    """diffusers ff.net.0.proj = [up; gate] -> native mlp.fc1 = [gate; up]。"""
    h = proj.shape[0] // 2
    return torch.cat([proj[h:], proj[:h]], dim=0)


def _put(out: dict, prov: dict, nk: str, weight: torch.Tensor, scale, src: str) -> None:
    out[nk] = weight
    prov[nk] = src
    if scale is not None:
        out[nk + "_scale"] = scale
        prov[nk + "_scale"] = src + "_scale"


def _ren(out: dict, prov: dict, weights: dict, qk: str, nk: str) -> None:
    w = weights.get(qk)
    if w is None:
        return
    _put(out, prov, nk, w, weights.get(qk + "_scale"), qk)


def _fuse_qkv(out: dict, prov: dict, weights: dict, p: str, np: str) -> None:
    qk, kk, vk = f"{p}.attn.to_q.weight", f"{p}.attn.to_k.weight", f"{p}.attn.to_v.weight"
    cat = torch.cat([weights[qk], weights[kk], weights[vk]], dim=0)
    scale = None
    if weights.get(qk + "_scale") is not None:
        scale = interleave_qkv(
            torch.cat([weights[qk + "_scale"], weights[kk + "_scale"], weights[vk + "_scale"]], dim=0)
        )
    _put(out, prov, f"{np}.attn.qkv_proj.weight", interleave_qkv(cat), scale, qk)


def _fuse_fc1(out: dict, prov: dict, weights: dict, p: str, np: str) -> None:
    w = weights[f"{p}.ff.net.0.proj.weight"]
    s = weights.get(f"{p}.ff.net.0.proj.weight_scale")
    _put(
        out,
        prov,
        f"{np}.mlp.fc1.weight",
        fc1_native(w),
        fc1_native(s) if s is not None else None,
        f"{p}.ff.net.0.proj.weight",
    )


def map_dit(weights: dict) -> tuple[dict, dict]:
    out: dict = {}
    prov: dict = {}
    renames = {
        "proj_in.weight": "video_patch_proj.weight",
        "proj_in.bias": "video_patch_proj.bias",
        "audio_proj_in.weight": "audio_patch_proj.weight",
        "audio_proj_in.bias": "audio_patch_proj.bias",
        "context_embedder.weight": "condition_proj.weight",
        "context_embedder.bias": "condition_proj.bias",
        "time_embedder.linear_1.weight": "time_embedder.proj_in.weight",
        "time_embedder.linear_1.bias": "time_embedder.proj_in.bias",
        "time_embedder.linear_2.weight": "time_embedder.proj_out.weight",
        "time_embedder.linear_2.bias": "time_embedder.proj_out.bias",
        "norm_out.linear.weight": "final_layer.adaln_proj.linear.weight",
        "norm_out.linear.bias": "final_layer.adaln_proj.linear.bias",
        "norm_out.norm.weight": "final_layer.norm.weight",
        "proj_out.weight": "final_layer.video_out.weight",
        "proj_out.bias": "final_layer.video_out.bias",
        "audio_proj_out.weight": "final_layer.audio_out.weight",
        "audio_proj_out.bias": "final_layer.audio_out.bias",
        "token_refiner.final_norm.weight": "token_refiner.final_norm.weight",  # nosec B105
    }
    for source_name, target_name in renames.items():
        _ren(out, prov, weights, source_name, target_name)

    refiner_idxs = sorted({int(k.split(".")[2]) for k in weights if k.startswith("token_refiner.refiner_blocks.")})
    for m in refiner_idxs:
        p, np = f"token_refiner.refiner_blocks.{m}", f"token_refiner.blocks.{m}"
        for a, b in (
            ("norm1.weight", "norm1.weight"),
            ("norm2.weight", "norm2.weight"),
            ("attn.norm_q.weight", "attn.q_norm.weight"),
            ("attn.norm_k.weight", "attn.k_norm.weight"),
        ):
            _ren(out, prov, weights, f"{p}.{a}", f"{np}.{b}")
        _ren(out, prov, weights, f"{p}.attn.to_out.0.weight", f"{np}.attn.out_proj.weight")
        _ren(out, prov, weights, f"{p}.ff.net.2.weight", f"{np}.mlp.fc2.weight")
        _fuse_qkv(out, prov, weights, p, np)
        _fuse_fc1(out, prov, weights, p, np)

    block_idxs = sorted({int(k.split(".")[1]) for k in weights if k.startswith("transformer_blocks.")})
    for n in block_idxs:
        p, np = f"transformer_blocks.{n}", f"blocks.{n}"
        for a, b in (
            ("norm1.weight", "norm1.weight"),
            ("norm2.weight", "norm2.weight"),
            ("adaln_proj.linear.weight", "adaln_proj.linear.weight"),
            ("adaln_proj.linear.bias", "adaln_proj.linear.bias"),
            ("attn.norm_q.weight", "attn.q_norm.weight"),
            ("attn.norm_k.weight", "attn.k_norm.weight"),
        ):
            _ren(out, prov, weights, f"{p}.{a}", f"{np}.{b}")
        _ren(out, prov, weights, f"{p}.attn.to_out.0.weight", f"{np}.attn.out_proj.weight")
        _ren(out, prov, weights, f"{p}.ff.net.2.weight", f"{np}.mlp.fc2.weight")
        _fuse_qkv(out, prov, weights, p, np)
        _fuse_fc1(out, prov, weights, p, np)
    return out, prov


# ----------------------------------------------------------------------------- 前缀剥离（audio_vae）
def strip_model(weights: dict, audio: bool = False) -> tuple[dict, dict]:
    out = {}
    prov = {}
    for k, t in weights.items():
        # 量化检查点可能带 "model." 前缀，也可能直接是运行时键名（如 decoder.*）。
        # 有前缀就剥掉，没有则原样保留（不再 assert，避免 decoder.register_tokens 这类键报错）。
        rest = k.removeprefix("model.")
        if audio and ".parametrizations.weight.original" in rest:
            head, idx = rest.rsplit(".parametrizations.weight.original", 1)
            nk = f"{head}.weight_{'g' if idx == '0' else 'v'}"
            out[nk] = t
            prov[nk] = k
        else:
            out[rest] = t
            prov[rest] = k
    return out, prov


# ------------------------------------------------------------- video_vae: diffusers -> native
VAE_HEAD_DIM = 64
VAE_NUM_HEADS = 32


def _vae_ren(out: dict, prov: dict, weights: dict, qk: str, nk: str) -> None:
    """把 qk（含可选的 *_scale）搬到 nk。qk 不存在则跳过。"""
    w = weights.get(qk)
    if w is None:
        return
    out[nk] = w
    prov[nk] = qk
    s = weights.get(qk + "_scale")
    if s is not None:
        out[nk + "_scale"] = s
        prov[nk + "_scale"] = qk + "_scale"


def map_video_vae(weights: dict) -> tuple[dict, dict]:
    """MiniMax-H3 VideoVAE：msmodelslim 量化 diffusers 键名 -> native FL2VA 键名。
    规则（均已对照 native 权重实测）：
      * encoder.down_blocks.<b>.resnets.<r>.<leaf>  -> encoder.down.<b>.block.<r>.<leaf>
        （conv_shortcut -> nin_shortcut）
      * encoder.down_blocks.<b>.downsamplers.0.conv -> encoder.down.<b>.downsample.conv
      * decoder.transformer_blocks.<i>.attn.to_q/to_k/to_v -> to_qkv（行交错 [q_h,k_h,v_h]，weight/bias/scale 同变换）
      * decoder.transformer_blocks.<i>.attn.to_out.0        -> attn.to_out
      * decoder.transformer_blocks.<i>.ff.net.0.proj        -> ff.w1（[up;gate] 半交换 -> [gate;up]，weight/bias/scale 同变换）
      * decoder.transformer_blocks.<i>.ff.net.2             -> ff.w2
      * decoder.proj_in                                     -> decoder.x_embedder
      * 其余键（conv_in/conv_out/norm_out/proj_out/register_tokens/norm1/2/scale1/2...）1:1 透传
    """
    out = {}
    prov = {}
    for k, t in weights.items():
        if k.endswith("_scale"):
            continue
        m = re.match(r"encoder\.down_blocks\.(\d+)\.resnets\.(\d+)\.(.+)", k)
        if m:
            b, r, leaf = m.groups()
            nk = f"encoder.down.{b}.block.{r}.{leaf.replace('conv_shortcut', 'nin_shortcut')}"
            out[nk] = t
            prov[nk] = k
            s = weights.get(k + "_scale")
            if s is not None:
                out[nk + "_scale"] = s
                prov[nk + "_scale"] = k + "_scale"
            continue
        m = re.match(r"encoder\.down_blocks\.(\d+)\.downsamplers\.(\d+)\.conv\.(.+)", k)
        if m:
            b, _d, leaf = m.groups()
            nk = f"encoder.down.{b}.downsample.conv.{leaf}"
            out[nk] = t
            prov[nk] = k
            s = weights.get(k + "_scale")
            if s is not None:
                out[nk + "_scale"] = s
                prov[nk + "_scale"] = k + "_scale"
            continue
        m = re.match(r"decoder\.transformer_blocks\.(\d+)\.(.+)", k)
        if m:
            i, rest = m.groups()
            p = f"decoder.transformer_blocks.{i}"
            if rest in ("norm1.weight", "norm2.weight", "scale1", "scale2"):
                out[k] = t
                prov[k] = k
                continue
            if rest == "attn.to_out.0.weight":
                _vae_ren(out, prov, weights, f"{p}.attn.to_out.0.weight", f"{p}.attn.to_out.weight")
                continue
            if rest == "attn.to_out.0.bias":
                _vae_ren(out, prov, weights, f"{p}.attn.to_out.0.bias", f"{p}.attn.to_out.bias")
                continue
            if rest == "ff.net.2.weight":
                _vae_ren(out, prov, weights, f"{p}.ff.net.2.weight", f"{p}.ff.w2.weight")
                continue
            if rest == "ff.net.2.bias":
                _vae_ren(out, prov, weights, f"{p}.ff.net.2.bias", f"{p}.ff.w2.bias")
                continue
            if rest == "ff.net.0.proj.weight":
                s = weights.get(k + "_scale")
                out[f"{p}.ff.w1.weight"] = fc1_native(t)
                prov[f"{p}.ff.w1.weight"] = k
                if s is not None:
                    out[f"{p}.ff.w1.weight_scale"] = fc1_native(s)
                    prov[f"{p}.ff.w1.weight_scale"] = k + "_scale"
                continue
            if rest == "ff.net.0.proj.bias":
                out[f"{p}.ff.w1.bias"] = fc1_native(t)
                prov[f"{p}.ff.w1.bias"] = k
                continue
            if rest in (
                "attn.to_q.weight",
                "attn.to_k.weight",
                "attn.to_v.weight",
                "attn.to_q.bias",
                "attn.to_k.bias",
                "attn.to_v.bias",
            ):
                continue  # 由 qkv 融合统一处理
            raise ValueError(f"video_vae 未处理的 transformer block 键: {k}")
        # 其余 1:1 透传（proj_in 由下方 rename 到 x_embedder，这里跳过）
        if k.startswith("decoder.proj_in."):
            continue
        out[k] = t
        prov[k] = k
        s = weights.get(k + "_scale")
        if s is not None:
            out[k + "_scale"] = s
            prov[k + "_scale"] = k + "_scale"

    # proj_in -> x_embedder（weight/bias 1:1）
    for leaf in ("weight", "bias"):
        _vae_ren(out, prov, weights, f"decoder.proj_in.{leaf}", f"decoder.x_embedder.{leaf}")

    # qkv 融合：to_q/to_k/to_v -> to_qkv（逐 block，行交错）
    for i in sorted({int(k.split(".")[2]) for k in weights if k.startswith("decoder.transformer_blocks.")}):
        p = f"decoder.transformer_blocks.{i}"
        qk, kk, vk = f"{p}.attn.to_q.weight", f"{p}.attn.to_k.weight", f"{p}.attn.to_v.weight"
        if weights.get(qk) is None:
            continue
        cat = torch.cat([weights[qk], weights[kk], weights[vk]], dim=0)
        out[f"{p}.attn.to_qkv.weight"] = interleave_qkv_hd(cat, VAE_HEAD_DIM, VAE_NUM_HEADS)
        prov[f"{p}.attn.to_qkv.weight"] = qk
        s = weights.get(qk + "_scale")
        if s is not None:
            scat = torch.cat([weights[qk + "_scale"], weights[kk + "_scale"], weights[vk + "_scale"]], dim=0)
            out[f"{p}.attn.to_qkv.weight_scale"] = interleave_qkv_hd(scat, VAE_HEAD_DIM, VAE_NUM_HEADS)
            prov[f"{p}.attn.to_qkv.weight_scale"] = qk + "_scale"
        bcat = torch.cat(
            [weights[f"{p}.attn.to_q.bias"], weights[f"{p}.attn.to_k.bias"], weights[f"{p}.attn.to_v.bias"]], dim=0
        )
        out[f"{p}.attn.to_qkv.bias"] = interleave_qkv_hd(bcat, VAE_HEAD_DIM, VAE_NUM_HEADS)
        prov[f"{p}.attn.to_qkv.bias"] = f"{p}.attn.to_q.bias"
    return out, prov


# ----------------------------------------------------------------------------- 写 shard
def write_component(out_dir: Path, tensors: dict, prefix_shard="model") -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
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
        if acc_bytes >= SHARD_SIZE:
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

    index_path = out_dir / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
        (out_dir / "quant_model_weights.safetensors.index.json").write_text(json.dumps(index, indent=2))

    if dequant_mode:
        return
    desc_path = quant_dir / "quant_model_description.json"
    if desc_path.exists():
        desc = json.loads(desc_path.read_text())
        native_desc = {nk: desc.get(prov.get(nk, ""), "FLOAT") for nk in sorted(nat)}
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

    shards = sorted(out_dir.glob("model-*.safetensors"))
    if len(shards) != 1:
        raise ValueError(f"{name} requires exactly one output shard, got {len(shards)}")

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
        target = out_dir / "model.safetensors"
        target.unlink(missing_ok=True)
        target.symlink_to(shards[0].name)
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
    for path_name in (
        *(QUANT_DIRS[name] for name in selected_components),
        *(name for name in selected_components),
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
    info = write_component(out_dir, nat)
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
def verify_keys(out_root: Path, native_root: Path, components: list[str], dequant_mode: bool) -> bool:
    ok = True
    for name in components:
        out_dir_name, _, _ = COMPONENTS[name]
        comp_dir = out_root / out_dir_name
        out_wm = json.loads((comp_dir / "model.safetensors.index.json").read_text())["weight_map"]
        nat = native_keys(native_root, name)
        miss = sorted(nat - set(out_wm))
        extra = sorted(set(out_wm) - nat)
        non_scale = [k for k in extra if not k.endswith("_scale")]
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
            log(f"   extra 均 {'无(float)' if dequant_mode else '为 *_scale 量化键'}，符合预期")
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
