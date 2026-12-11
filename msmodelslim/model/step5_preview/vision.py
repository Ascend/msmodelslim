# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodelslim is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Step5 vision encoder — ported from the official
``the model vendor's inference/vision_encoder.py (model-vendor code)`` (model-vendor code),
self-developed integration. CLIP-style ViT with 2D RoPE, layer-scale and two
Conv2d downsamplers. Kept structurally faithful so checkpoint weights load
under the checkpoint's ``vision_model.*`` names.
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch import nn
import torch.nn.functional as F
from transformers.activations import ACT2FN


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x = x.reshape(*x.shape[:-1], -1, 2)
    x1, x2 = x.unbind(dim=-1)
    x = torch.stack((-x2, x1), dim=-1)
    return x.reshape(*x.shape[:-2], -1)


def apply_rotary_emb(freqs, t, start_index: int = 0, scale: float = 1.0, seq_dim: int = -2) -> torch.Tensor:
    dtype = t.dtype
    if t.ndim == 3:
        seq_len = t.shape[seq_dim]
        freqs = freqs[-seq_len:]
    rot_dim = freqs.shape[-1]
    end_index = start_index + rot_dim
    t_left, t, t_right = t[..., :start_index], t[..., start_index:end_index], t[..., end_index:]
    t = (t * freqs.cos() * scale) + (rotate_half(t) * freqs.sin() * scale)
    return torch.cat((t_left, t, t_right), dim=-1).type(dtype)


class EncoderRope2D(nn.Module):
    def __init__(
        self, dim, max_grid_height, max_grid_width, use_cls_token=False, theta=10000, theta_rescale_factor=1.0
    ):
        super().__init__()
        self.dim = dim
        self.max_grid_height = max_grid_height
        self.max_grid_width = max_grid_width
        self.use_cls_token = use_cls_token
        self.theta = theta * theta_rescale_factor ** (dim / (dim - 2))
        cache = self._compute_2d_freqs()
        self.register_buffer("freqs_cache", cache, persistent=False)
        self._cache_signature = None

    def _compute_inv_freq(self, base, dim, device=None):
        return 1.0 / (base ** (torch.arange(0, dim, 2, device=device)[: (dim // 2)].float() / dim))

    def _compute_freqs(self, t, inv_freq):
        freqs = torch.einsum("..., f -> ... f", t.type(inv_freq.dtype), inv_freq)
        return freqs.repeat_interleave(2, dim=-1)

    def _compute_2d_freqs(self, device=None):
        gh = torch.arange(self.max_grid_height, dtype=torch.float, device=device)
        gw = torch.arange(self.max_grid_width, dtype=torch.float, device=device)
        if self.use_cls_token:
            gh = gh + 1
            gw = gw + 1
        inv_freq = self._compute_inv_freq(self.theta, self.dim // 2, device=device)
        freqs_h = self._compute_freqs(gh, inv_freq)[:, None].expand(self.max_grid_height, self.max_grid_width, -1)
        freqs_w = self._compute_freqs(gw, inv_freq)[None, :].expand(self.max_grid_height, self.max_grid_width, -1)
        freqs = torch.cat([freqs_w, freqs_h], dim=-1).reshape(self.max_grid_height * self.max_grid_width, -1)
        if self.use_cls_token:
            freqs = torch.cat([torch.zeros(1, freqs.shape[-1], device=device), freqs], dim=0)
        return freqs[None, None, ...]

    def forward(self, q, k, grid_hw: Tuple[int, int]):
        # freqs_cache is a register_buffer(persistent=False) refreshed on
        # device/dtype change, which pylint cannot see through:
        # pylint: disable=attribute-defined-outside-init
        signature = (q.device, q.dtype)
        if self._cache_signature != signature:
            self.freqs_cache = self._compute_2d_freqs(device=q.device).to(q.dtype)
            self._cache_signature = signature
        if not (0 < grid_hw[0] <= self.max_grid_height and 0 < grid_hw[1] <= self.max_grid_width):
            raise ValueError(f"RoPE grid {grid_hw} exceeds configured grid")
        if grid_hw[0] != self.max_grid_height or grid_hw[1] != self.max_grid_width:
            rows = torch.arange(grid_hw[0], device=q.device).view(-1, 1)
            cols = torch.arange(grid_hw[1], device=q.device).view(1, -1)
            positions = (rows * self.max_grid_width + cols).reshape(-1).to(torch.long)
            if self.use_cls_token:
                positions = torch.cat([torch.zeros(1, device=q.device, dtype=torch.long), positions + 1], dim=0)
            freqs = self.freqs_cache.index_select(2, positions)
        else:
            freqs = self.freqs_cache
        q = apply_rotary_emb(freqs, q)
        k = apply_rotary_emb(freqs, k)
        return q, k


class EncoderLayerScale(nn.Module):
    def __init__(self, dim: int, init_values: float):
        super().__init__()
        self.gamma = nn.Parameter(torch.full((dim,), init_values))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states * self.gamma


class EncoderMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, hidden_act: str):
        super().__init__()
        self.c_fc = nn.Linear(hidden_size, intermediate_size, bias=True)
        self.act_fn = ACT2FN[hidden_act]
        self.c_proj = nn.Linear(intermediate_size, hidden_size, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.c_proj(self.act_fn(self.c_fc(hidden_states)))


class EncoderVisionAttention(nn.Module):
    def __init__(
        self,
        hidden_size,
        num_heads,
        max_grid_height,
        max_grid_width,
        use_cls_token=False,
        use_rope2d=True,
        rope_theta=10000,
        rope_theta_rescale_factor=1.0,
        rope_freqs_for="lang",
    ):
        super().__init__()
        assert hidden_size % num_heads == 0  # nosec B101 - static config invariant
        assert not (use_rope2d and (hidden_size // num_heads) % 4)  # nosec B101 - static config invariant
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim**-0.5
        self.in_proj_weight = nn.Parameter(torch.zeros(hidden_size * 3, hidden_size))
        self.in_proj_bias = nn.Parameter(torch.zeros(hidden_size * 3))
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=True)
        self.rope = (
            EncoderRope2D(
                dim=self.head_dim,
                max_grid_height=max_grid_height,
                max_grid_width=max_grid_width,
                use_cls_token=use_cls_token,
                theta=rope_theta,
                theta_rescale_factor=rope_theta_rescale_factor,
            )
            if use_rope2d
            else None
        )

    def forward(self, hidden_states: torch.Tensor, grid_hw: Tuple[int, int]) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        qkv = F.linear(hidden_states, self.in_proj_weight, self.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        if self.rope is not None:
            q, k = self.rope(q, k, grid_hw=grid_hw)
        v = v.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        attn_output = F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=self.scale)
        attn_output = attn_output.transpose(1, 2).reshape(bsz, seq_len, self.num_heads * self.head_dim)
        return self.out_proj(attn_output)


class EncoderVisionBlock(nn.Module):
    def __init__(
        self,
        hidden_size,
        num_heads,
        mlp_ratio,
        hidden_act,
        layer_norm_eps,
        ls_init_value=None,
        max_grid_height=None,
        max_grid_width=None,
        use_cls_token=False,
        use_rope2d=True,
        rope_kwargs=None,
    ):
        super().__init__()
        rope_kwargs = rope_kwargs or {}
        self.attn = EncoderVisionAttention(
            hidden_size,
            num_heads,
            max_grid_height=max_grid_height,
            max_grid_width=max_grid_width,
            use_cls_token=use_cls_token,
            use_rope2d=use_rope2d,
            **rope_kwargs,
        )
        self.ln_1 = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.ln_2 = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        intermediate = int(hidden_size * mlp_ratio)
        self.mlp = EncoderMLP(hidden_size, intermediate, hidden_act)
        self.ls_1 = EncoderLayerScale(hidden_size, ls_init_value) if ls_init_value is not None else nn.Identity()
        self.ls_2 = EncoderLayerScale(hidden_size, ls_init_value) if ls_init_value is not None else nn.Identity()

    def forward(self, hidden_states: torch.Tensor, grid_hw: Tuple[int, int]) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.ln_1(hidden_states)
        hidden_states = self.attn(hidden_states, grid_hw=grid_hw)
        hidden_states = residual + self.ls_1(hidden_states)
        residual = hidden_states
        hidden_states = self.ln_2(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + self.ls_2(hidden_states)


class EncoderVisionTransformer(nn.Module):
    def __init__(
        self,
        embed_dim,
        depth,
        num_heads,
        mlp_ratio,
        hidden_act,
        layer_norm_eps,
        ls_init_value=None,
        max_grid_height=None,
        max_grid_width=None,
        use_cls_token=False,
        use_rope2d=True,
        rope_kwargs=None,
    ):
        super().__init__()
        rope_kwargs = rope_kwargs or {}
        self.resblocks = nn.ModuleList(
            [
                EncoderVisionBlock(
                    embed_dim,
                    num_heads,
                    mlp_ratio,
                    hidden_act,
                    layer_norm_eps,
                    max_grid_height=max_grid_height,
                    max_grid_width=max_grid_width,
                    use_cls_token=use_cls_token,
                    use_rope2d=use_rope2d,
                    ls_init_value=ls_init_value,
                    rope_kwargs=rope_kwargs,
                )
                for _ in range(depth)
            ]
        )

    def forward(self, hidden_states: torch.Tensor, grid_hw: Tuple[int, int]) -> torch.Tensor:
        for block in self.resblocks:
            hidden_states = block(hidden_states, grid_hw=grid_hw)
        return hidden_states


class Step5VisionEncoder(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.hidden_size = int(config["width"])
        self.num_heads = int(config["heads"])
        self.num_hidden_layers = int(config["layers"])
        self.patch_size = int(config["patch_size"])
        self.image_size = int(config["image_size"])
        self.use_cls_token = bool(config.get("use_cls_token", False))
        if self.use_cls_token:
            raise ValueError(
                "use_cls_token=True is not supported by Step-5-Preview: the "
                "checkpoint carries no class-embedding parameters (grid-tile "
                "posemb scheme); class_embedding stays None by design."
            )
        self.use_rope2d = bool(config.get("use_rope2d", True))
        self.use_abs_posemb = bool(config.get("use_abs_posemb", True))
        self.layer_norm_eps = float(config.get("layer_norm_eps", 1e-5))
        self.mlp_ratio = float(config.get("mlp_ratio", 8960 / 1536))
        self.ls_init_value = config.get("ls_init_value")
        self.hidden_act = config.get("hidden_act", "quick_gelu")
        # checkpoint carries ln_pre weights, config turns ln_post off
        self.use_ln_pre = bool(config.get("use_ln_pre", True))
        self.use_ln_post = bool(config.get("use_ln_post", False))
        self.num_channels = int(config.get("num_channels", 3))

        self.conv1 = nn.Conv2d(
            self.num_channels, self.hidden_size, kernel_size=self.patch_size, stride=self.patch_size, bias=False
        )
        self.ln_pre = nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps) if self.use_ln_pre else nn.Identity()
        self.ln_post = nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps) if self.use_ln_post else nn.Identity()

        grid_size = self.image_size // self.patch_size
        self.base_grid = (grid_size, grid_size)
        self.class_embedding = None
        if self.use_abs_posemb:
            self.posemb_grid_size = grid_size
            self.positional_embedding = nn.Parameter(
                (self.hidden_size**-0.5)
                * torch.randn(int(self.use_cls_token) + self.posemb_grid_size**2, self.hidden_size)
            )

        self.transformer = EncoderVisionTransformer(
            embed_dim=self.hidden_size,
            depth=self.num_hidden_layers,
            num_heads=self.num_heads,
            mlp_ratio=self.mlp_ratio,
            hidden_act=self.hidden_act,
            layer_norm_eps=self.layer_norm_eps,
            ls_init_value=self.ls_init_value,
            max_grid_height=self.base_grid[0],
            max_grid_width=self.base_grid[1],
            use_cls_token=self.use_cls_token,
            use_rope2d=self.use_rope2d,
            rope_kwargs={
                "rope_theta": float(config.get("rope_theta", 10000)),
                "rope_theta_rescale_factor": float(config.get("rope_theta_rescale_factor", 1.0)),
                "rope_freqs_for": config.get("rope_freqs_for", "lang"),
            },
        )
        self.vit_downsampler1 = nn.Conv2d(self.hidden_size, self.hidden_size * 2, kernel_size=3, stride=2, padding=1)
        self.vit_downsampler2 = nn.Conv2d(
            self.hidden_size * 2, self.hidden_size * 4, kernel_size=3, stride=2, padding=1
        )

    def sample_abs_posemb(self, grid_h: int, grid_w: int):
        if self.posemb_grid_size == grid_h and self.posemb_grid_size == grid_w:
            return self.positional_embedding[None, ...]
        pos_embed = self.positional_embedding
        if self.use_cls_token:
            cls_emb, pos_embed = pos_embed[:1], pos_embed[1:]
        pos_embed = (
            pos_embed.reshape(1, self.posemb_grid_size, self.posemb_grid_size, -1).permute(0, 3, 1, 2).contiguous()
        )
        pos_embed = F.interpolate(pos_embed, size=(grid_h, grid_w), mode="bilinear", align_corners=False)
        pos_embed = pos_embed.permute(0, 2, 3, 1).reshape(-1, self.hidden_size)
        if self.use_cls_token:
            pos_embed = torch.cat([cls_emb, pos_embed], dim=0)
        return pos_embed[None, ...]

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if pixel_values.ndim != 4:
            raise ValueError("pixel_values must have shape [images, channels, height, width]")
        bsz, _, height, width = pixel_values.shape
        grid_h, grid_w = height // self.patch_size, width // self.patch_size
        hidden_state = self.conv1(pixel_values)
        hidden_state = hidden_state.flatten(2).transpose(1, 2)
        if self.use_cls_token:
            cls_token = self.class_embedding.view(1, 1, -1).expand(bsz, -1, -1)
            hidden_state = torch.cat([cls_token, hidden_state], dim=1)
        if self.use_abs_posemb:
            hidden_state = hidden_state + self.sample_abs_posemb(grid_h, grid_w)
        hidden_state = self.ln_pre(hidden_state)
        hidden_state = self.transformer(hidden_state, grid_hw=(grid_h, grid_w))
        if self.use_ln_post:
            hidden_state = self.ln_post(hidden_state)
        if self.use_cls_token:
            hidden_state = hidden_state[:, 1:, :]
        return hidden_state
