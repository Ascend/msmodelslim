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

# MiniMax-H3 native weight mapping primitives.

# Dequantization, quantized checkpoint loading, and diffusers -> native
# weight-name/tensor mapping. Persistence and orchestration live in
# ``native_mapper``.

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Optional

import torch
from safetensors import safe_open

# ---------------- Native weight mapping ----------------
BLOCK_SIZE = 32
DIT_HEAD_DIM = 128
DIT_NUM_HEADS = 56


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


def unpack_int4_rows(weight: torch.Tensor) -> torch.Tensor:
    """int4 行对打包 (r, n) -> 逻辑行 int8 (2r, n)。
    低 nibble = 偶行，高 nibble = 奇行，nibble 为二进制补码 -8..7（与 w4a8_pack_int4 互逆）。
    """
    w = weight.to(torch.int64)
    r, n = w.shape
    u = torch.empty((2 * r, n), dtype=torch.int64, device=weight.device)
    u[0::2] = w & 0x0F
    u[1::2] = (w >> 4) & 0x0F
    return (u - 16 * (u >= 8)).to(torch.int8)


def pack_int4_rows(weight: torch.Tensor) -> torch.Tensor:
    """逻辑行 int8 (2r, n) -> int4 行对打包 (r, n)。偶行低 nibble、奇行高 nibble。"""
    w = weight.to(torch.int64)
    rows, n = w.shape
    if rows % 2:
        raise ValueError(f"cannot pack odd row count {rows} into int4 row pairs")
    even = w[0::2] & 0x0F
    odd = (w[1::2] & 0x0F) << 4
    return (even | odd).to(torch.int8)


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


def _side_key(qk: str, suffix: str) -> str:
    """量化伴生键：_scale/_offset 直接追加到 weight 键；scale_bias 把 .weight 换成 .scale_bias。"""
    if suffix == "_scale_bias" and qk.endswith(".weight"):
        return qk[: -len(".weight")] + ".scale_bias"
    return qk + suffix


def _ren_side(out: dict, prov: dict, weights: dict, qk: str, nk: str) -> None:
    """把 qk 的 *_weight_offset / *_scale_bias 伴生键原样搬到 nk（1:1 rename）。"""
    for suffix in ("_offset", "_scale_bias"):
        s = weights.get(_side_key(qk, suffix))
        if s is not None:
            dst = (
                f"{nk[: -len('.weight')]}.{suffix[1:]}"
                if suffix == "_scale_bias" and nk.endswith(".weight")
                else nk + suffix
            )
            out[dst] = s
            prov[dst] = _side_key(qk, suffix)


def _ren(out: dict, prov: dict, weights: dict, qk: str, nk: str) -> None:
    w = weights.get(qk)
    if w is None:
        return
    _put(out, prov, nk, w, weights.get(qk + "_scale"), qk)
    _ren_side(out, prov, weights, qk, nk)


def _wrapped_weight_key(qk: str, weights: dict) -> str:
    """NonFusion 包装后 linear 键带 `.linear` 前缀，返回实际存在的 weight 键。"""
    if qk in weights:
        return qk
    wrapped = f"{qk[: -len('.weight')]}.linear.weight"
    if wrapped in weights:
        return wrapped
    raise KeyError(f"missing quantized weight key: {qk} (wrapped={wrapped})")


def _side_key_resolved(qk: str, suffix: str, weights: dict) -> Optional[str]:
    """按实际存在的 weight 键解析伴生键（兼容 `.linear` 包装前缀）；不存在返回 None。"""
    base = _wrapped_weight_key(qk, weights)
    key = _side_key(base, suffix)
    return key if key in weights else None


def _fuse_smooth_mul_scale(out: dict, prov: dict, weights: dict, qk: str, nk: str) -> None:
    """把 NonFusion 包装的输入侧 1/s（div.mul_scale）透传到 native 融合键。

    saver 以包装器模块名（qk 去掉 .weight）写 div.mul_scale，权重键则带 .linear 前缀。
    """
    src = f"{qk[: -len('.weight')]}.div.mul_scale"
    if src in weights:
        out[f"{nk}.div.mul_scale"] = weights[src]
        prov[f"{nk}.div.mul_scale"] = src


def _fuse_qkv(out: dict, prov: dict, weights: dict, p: str, np: str) -> None:
    qk, kk, vk = f"{p}.attn.to_q.weight", f"{p}.attn.to_k.weight", f"{p}.attn.to_v.weight"
    wqk = _wrapped_weight_key(qk, weights)
    wkk = _wrapped_weight_key(kk, weights)
    wvk = _wrapped_weight_key(vk, weights)
    wq, wk, wv = weights[wqk], weights[wkk], weights[wvk]

    def _qfmt(key: str, w: torch.Tensor) -> str:
        """量化表示格式：W4A8 行对打包 / W4A4 int4 值域 int8 容器 / 其余视为 W8A8。"""
        if weights.get(_side_key_resolved(key, "_scale_bias", weights)) is not None:
            return "packed"
        if w.dtype == torch.int8 and w.numel() and int(w.min()) >= -8 and int(w.max()) <= 7:
            return "int4"
        return "int8"

    if len({_qfmt(qk, wq), _qfmt(kk, wk), _qfmt(vk, wv)}) > 1:
        # q/k/v 精度不一致：无法融合为单一 qkv_proj，拆分独立 q/k/v_proj 键，
        # 每个投影保持自身量化格式（如 q/k W4A4、v W8A8）。
        _fuse_qkv_split(
            out,
            prov,
            weights,
            ((qk, wqk, wq, "q"), (kk, wkk, wk, "k"), (vk, wvk, wv, "v")),
            np,
        )
        return

    packed = _qfmt(qk, wq) == "packed"  # W4A8 行对打包
    if packed:
        wq, wk, wv = (unpack_int4_rows(w) for w in (wq, wk, wv))
    fused = interleave_qkv(torch.cat([wq, wk, wv], dim=0))
    if packed:
        fused = pack_int4_rows(fused)
    _put(out, prov, f"{np}.attn.qkv_proj.weight", fused, None, wqk)
    nk = f"{np}.attn.qkv_proj"
    sq = _side_key_resolved(qk, "_scale", weights)
    sk = _side_key_resolved(kk, "_scale", weights)
    sv = _side_key_resolved(vk, "_scale", weights)
    if sq is not None:
        scat = torch.cat([weights[sq], weights[sk], weights[sv]], dim=0)
        out[nk + ".weight_scale"] = interleave_qkv(scat)
        prov[nk + ".weight_scale"] = sq
    for suffix in ("_offset", "_scale_bias"):
        sq, sk, sv = (_side_key_resolved(x, suffix, weights) for x in (qk, kk, vk))
        if sq is not None:
            side = torch.cat([weights[sq], weights[sk], weights[sv]], dim=0)
            dst = f"{nk}.{'weight_offset' if suffix == '_offset' else 'scale_bias'}"
            out[dst] = interleave_qkv(side)
            prov[dst] = sq
    _fuse_smooth_mul_scale(out, prov, weights, qk, nk)


def _fuse_qkv_split(out: dict, prov: dict, weights: dict, parts, np: str) -> None:
    """q/k/v 精度不一致时拆分独立 q_proj/k_proj/v_proj 键（各自保持自身格式与伴生键）。"""
    for qk, wqk, w, part in parts:
        nk = f"{np}.attn.{part}_proj"
        out[nk + ".weight"] = w
        prov[nk + ".weight"] = wqk
        for suffix, dst in (
            ("_scale", ".weight_scale"),
            ("_offset", ".weight_offset"),
            ("_scale_bias", ".scale_bias"),
        ):
            s = _side_key_resolved(qk, suffix, weights)
            if s is not None:
                out[nk + dst] = weights[s]
                prov[nk + dst] = s
        _fuse_smooth_mul_scale(out, prov, weights, qk, nk)


def _fuse_fc1(out: dict, prov: dict, weights: dict, p: str, np: str) -> None:
    qk = f"{p}.ff.net.0.proj.weight"
    wqk = _wrapped_weight_key(qk, weights)
    w = weights[wqk]
    s = weights.get(_side_key_resolved(qk, "_scale", weights))
    _put(
        out,
        prov,
        f"{np}.mlp.fc1.weight",
        fc1_native(w),
        fc1_native(s) if s is not None else None,
        wqk,
    )
    for suffix in ("_offset", "_scale_bias"):
        side = weights.get(_side_key_resolved(qk, suffix, weights))
        if side is not None:
            dst = f"{np}.mlp.fc1.{'weight_offset' if suffix == '_offset' else 'scale_bias'}"
            out[dst] = fc1_native(side)
            prov[dst] = _side_key_resolved(qk, suffix, weights)
    _fuse_smooth_mul_scale(out, prov, weights, qk, f"{np}.mlp.fc1")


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
    for suffix in ("_scale", "_offset", "_scale_bias"):
        s = weights.get(_side_key(qk, suffix))
        if s is not None:
            dst = nk + suffix
            if suffix == "_scale_bias" and nk.endswith(".weight"):
                dst = nk[: -len(".weight")] + ".scale_bias"
            out[dst] = s
            prov[dst] = _side_key(qk, suffix)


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
        if k.endswith("_scale") or k.endswith("_offset") or k.endswith(".scale_bias"):
            continue
        m = re.match(r"encoder\.down_blocks\.(\d+)\.resnets\.(\d+)\.(.+)", k)
        if m:
            b, r, leaf = m.groups()
            nk = f"encoder.down.{b}.block.{r}.{leaf.replace('conv_shortcut', 'nin_shortcut')}"
            out[nk] = t
            prov[nk] = k
            for suffix in ("_scale", "_offset", "_scale_bias"):
                s = weights.get(_side_key(k, suffix))
                if s is not None:
                    out[nk + suffix] = s
                    prov[nk + suffix] = _side_key(k, suffix)
            continue
        m = re.match(r"encoder\.down_blocks\.(\d+)\.downsamplers\.(\d+)\.conv\.(.+)", k)
        if m:
            b, _d, leaf = m.groups()
            nk = f"encoder.down.{b}.downsample.conv.{leaf}"
            out[nk] = t
            prov[nk] = k
            for suffix in ("_scale", "_offset", "_scale_bias"):
                s = weights.get(_side_key(k, suffix))
                if s is not None:
                    out[nk + suffix] = s
                    prov[nk + suffix] = _side_key(k, suffix)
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
                out[f"{p}.ff.w1.weight"] = fc1_native(t)
                prov[f"{p}.ff.w1.weight"] = k
                for suffix in ("_scale", "_offset", "_scale_bias"):
                    s = weights.get(_side_key(k, suffix))
                    if s is not None:
                        dst = f"{p}.ff.w1.{'weight_scale' if suffix == '_scale' else 'weight_offset' if suffix == '_offset' else 'scale_bias'}"
                        out[dst] = fc1_native(s)
                        prov[dst] = _side_key(k, suffix)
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
        for suffix in ("_scale", "_offset", "_scale_bias"):
            s = weights.get(_side_key(k, suffix))
            if s is not None:
                dst = k + suffix
                if suffix == "_scale_bias" and k.endswith(".weight"):
                    dst = k[: -len(".weight")] + ".scale_bias"
                out[dst] = s
                prov[dst] = _side_key(k, suffix)

    # proj_in -> x_embedder（weight/bias 1:1）
    for leaf in ("weight", "bias"):
        _vae_ren(out, prov, weights, f"decoder.proj_in.{leaf}", f"decoder.x_embedder.{leaf}")

    # qkv 融合：to_q/to_k/to_v -> to_qkv（逐 block，行交错）
    for i in sorted({int(k.split(".")[2]) for k in weights if k.startswith("decoder.transformer_blocks.")}):
        p = f"decoder.transformer_blocks.{i}"
        qk, kk, vk = f"{p}.attn.to_q.weight", f"{p}.attn.to_k.weight", f"{p}.attn.to_v.weight"
        if weights.get(qk) is None:
            continue
        wq, wk, wv = weights[qk], weights[kk], weights[vk]
        packed = weights.get(_side_key(qk, "_scale_bias")) is not None
        if packed:
            wq, wk, wv = (unpack_int4_rows(w) for w in (wq, wk, wv))
        fused = interleave_qkv_hd(torch.cat([wq, wk, wv], dim=0), VAE_HEAD_DIM, VAE_NUM_HEADS)
        if packed:
            fused = pack_int4_rows(fused)
        out[f"{p}.attn.to_qkv.weight"] = fused
        prov[f"{p}.attn.to_qkv.weight"] = qk
        for suffix in ("_scale", "_offset", "_scale_bias"):
            sq, sk, sv = (_side_key(x, suffix) for x in (qk, kk, vk))
            if weights.get(sq) is not None:
                side = torch.cat([weights[sq], weights[sk], weights[sv]], dim=0)
                dst = f"{p}.attn.to_qkv.{'weight_scale' if suffix == '_scale' else 'weight_offset' if suffix == '_offset' else 'scale_bias'}"
                out[dst] = interleave_qkv_hd(side, VAE_HEAD_DIM, VAE_NUM_HEADS)
                prov[dst] = sq
        bq = weights.get(f"{p}.attn.to_q.bias")
        if bq is not None:
            bcat = torch.cat([bq, weights[f"{p}.attn.to_k.bias"], weights[f"{p}.attn.to_v.bias"]], dim=0)
            out[f"{p}.attn.to_qkv.bias"] = interleave_qkv_hd(bcat, VAE_HEAD_DIM, VAE_NUM_HEADS)
            prov[f"{p}.attn.to_qkv.bias"] = f"{p}.attn.to_q.bias"
    return out, prov
