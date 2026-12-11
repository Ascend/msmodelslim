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
"""Step5 text decoder (TP=1, plain nn.Linear) — self-developed port of the official
Step-5 inference model, simplified for quantization:

* no tensor parallelism: every projection is a plain ``nn.Linear`` (TP=1);
* routed MoE experts are unpacked from the stacked 3-D checkpoint tensors into
  per-expert ``moe.experts.<i>.{gate,up,down}_proj`` ``nn.Linear`` modules so the
  ``linear_quant`` processor can target them;
* fp8-stored expert weights are dequantised to bf16 at load time
  (``weight = fp8.to(bf16) * scale_inv``, 128x128 per-block inverse scales);
* attention uses explicit GQA + sliding-window masks (no custom kernel / cache);
  sparse layers are treated as sliding layers (structural and numerical match
  for short-context calibration and text-only eval);
* the model can be constructed with an arbitrary number of layers (the
  quantization runner builds a 1-layer skeleton and appends layers lazily).

This implementation does not depend on the msmodelslim built-in Step-5 adapter.
"""

from __future__ import annotations

import copy
import os
from typing import Optional, Tuple

import torch
import torch.distributed as dist
from torch import nn


def resolve_expert_ep_range(num_experts: int) -> Tuple[int, int, int, int]:
    """Contiguous expert-parallel shard: (ep_size, ep_rank, start, end).

    EP is opt-in (env ``MSMODELSLIM_EP=1``). Uses the process group when
    ``torch.distributed`` is initialized, else the ``RANK``/``WORLD_SIZE`` env
    vars (set by ``setup_distributed``) so per-rank subgraph configs are correct
    even before dist init completes. Default: full range [0, num_experts).
    """
    if num_experts <= 0:
        return 1, 0, 0, 0
    if os.environ.get("MSMODELSLIM_EP") != "1":
        return 1, 0, 0, num_experts
    if dist.is_initialized() and dist.get_world_size() > 1:
        world_size = dist.get_world_size()
        rank = dist.get_rank()
    else:
        try:
            world_size = int(os.environ.get("WORLD_SIZE", "1"))
            rank = int(os.environ.get("RANK", "0"))
        except (TypeError, ValueError):
            return 1, 0, 0, num_experts
    if world_size <= 1:
        return 1, 0, 0, num_experts
    if num_experts % world_size != 0:
        raise ValueError(f"num_experts {num_experts} not divisible by world_size {world_size}")
    n_local = num_experts // world_size
    start = rank * n_local
    return world_size, rank, start, start + n_local


# --------------------------------------------------------------------------- #
# RoPE
# --------------------------------------------------------------------------- #


def _build_rope_cache(rotary_span, theta, max_position, device, dtype, scaling=None):
    inv_freq = 1.0 / (theta ** (torch.arange(0, rotary_span, 2, dtype=torch.float32, device=device) / rotary_span))
    if scaling and isinstance(scaling, dict):
        if scaling.get("factor", 1.0) != 1.0:
            factor = float(scaling["factor"])
            low = float(scaling.get("low_freq_factor", 1.0))
            high = float(scaling.get("high_freq_factor", 32.0))
            n = inv_freq.numel()
            wave = torch.arange(n, dtype=torch.float32, device=inv_freq.device)
            smooth = n * (1.0 - wave / n) * (1 - low / high) + low / high
            smooth = smooth.clamp(min=low, max=high)
            inv_freq = inv_freq / (smooth * factor + 1.0 - smooth)
    t = torch.arange(max_position, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # (max_position, rotary_span/2); NEOX-paired
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #


class Step5Config:
    """Text decoder config parsed from the checkpoint ``config.json`` ``text_config``."""

    def __init__(self, text_cfg: dict, top_cfg: dict):
        self.model_type = text_cfg.get("model_type", "step5")
        self.hidden_size = int(text_cfg["hidden_size"])
        self.intermediate_size = int(text_cfg["intermediate_size"])
        self.num_hidden_layers = int(text_cfg["num_hidden_layers"])
        self.vocab_size = int(text_cfg["vocab_size"])
        self.rms_norm_eps = float(text_cfg.get("rms_norm_eps", 1e-5))
        self.fp32_residual_connection = bool(text_cfg.get("fp32_residual_connection", True))
        self.num_attention_heads = int(text_cfg["num_attention_heads"])
        self.num_attention_groups = int(text_cfg.get("num_attention_groups", 1))
        self.head_dim = int(text_cfg.get("head_dim", self.hidden_size // self.num_attention_heads))
        self.sliding_window = int(text_cfg.get("sliding_window", 0)) or None
        self.partial_rotary_factors = text_cfg.get("partial_rotary_factors")
        self.rope_theta = text_cfg.get("rope_theta", [10000.0])
        self.rope_scaling = text_cfg.get("rope_scaling")
        self.yarn_only_types = text_cfg.get("yarn_only_types") or []
        self.layer_types = text_cfg.get("layer_types")
        self.use_head_wise_attn_gate = bool(text_cfg.get("use_head_wise_attn_gate", True))
        self.use_moe = bool(text_cfg.get("use_moe", False))
        self.moe_num_experts = int(text_cfg.get("moe_num_experts", 0))
        self.moe_top_k = int(text_cfg.get("moe_top_k", 0))
        self.moe_intermediate_size = int(text_cfg.get("moe_intermediate_size", 0))
        self.share_expert_dim = int(text_cfg.get("share_expert_dim", 0))
        self.moe_layer_list = set(int(x) for x in (text_cfg.get("moe_layer_list") or []))
        self.num_nextn_predict_layers = int(text_cfg.get("num_nextn_predict_layers", 0))
        self.swiglu_limits = text_cfg.get("swiglu_limits") or [7.0]
        self.swiglu_limits_shared = text_cfg.get("swiglu_limits_shared") or [7.0]
        self.norm_expert_weight = bool(text_cfg.get("norm_expert_weight", True))
        self.moe_router_scaling_factor = float(text_cfg.get("moe_router_scaling_factor", 1.0))
        self.use_moe_router_bias = bool(text_cfg.get("use_moe_router_bias", False))
        self.torch_dtype = text_cfg.get("torch_dtype", "bfloat16")
        self.max_position_embeddings = int(text_cfg.get("max_position_embeddings", 4096))
        self.sparse_config = text_cfg.get("sparse_config") or {}

    def is_sparse_layer(self, layer_idx: int) -> bool:
        """Sparse-attention layers are the ``full_attention`` layers (every 4th, 23 of 92)."""
        if not (self.sparse_config or {}).get("enabled", False):
            return False
        if isinstance(self.layer_types, list) and layer_idx < len(self.layer_types):
            return self.layer_types[layer_idx] == "full_attention"
        return layer_idx % 4 == 3

    def layer_type(self, layer_idx: int) -> str:
        if isinstance(self.layer_types, list) and layer_idx < len(self.layer_types):
            return self.layer_types[layer_idx]
        return "full_attention" if self.is_sparse_layer(layer_idx) else "sliding_attention"

    def sliding_window_for(self, layer_idx: int):
        """Vendor inference/model.py:470 — window applies ONLY to sliding_attention
        layers; full-attention (DSA) layers ignore it (metadata builder aside).
        """
        if self.layer_type(layer_idx) != "sliding_attention":
            return None
        return self.sliding_window

    def rope_scaling_for(self, layer_idx: int):
        """Vendor inference/model.py:476 — yarn scaling only on yarn_only_types layers
        (config: ['full_attention']). Other layers use plain theta rope.
        """
        if self.rope_scaling is None:
            return None
        if self.yarn_only_types and self.layer_type(layer_idx) not in self.yarn_only_types:
            return None
        return self.rope_scaling

    @property
    def kv_heads(self) -> int:
        return self.num_attention_groups

    @property
    def kv_dim(self) -> int:
        return self.kv_heads * self.head_dim

    @property
    def q_dim(self) -> int:
        return self.num_attention_heads * self.head_dim

    def is_moe_layer(self, layer_idx: int) -> bool:
        return layer_idx in self.moe_layer_list

    def swiglu_limit(self, layer_idx: int) -> float:
        return float(self.swiglu_limits[layer_idx]) if layer_idx < len(self.swiglu_limits) else 7.0

    def swiglu_limit_shared(self, layer_idx: int) -> float:
        return float(self.swiglu_limits_shared[layer_idx]) if layer_idx < len(self.swiglu_limits_shared) else 7.0

    def rope_theta_for(self, layer_idx: int) -> float:
        if isinstance(self.rope_theta, list) and layer_idx < len(self.rope_theta):
            return float(self.rope_theta[layer_idx])
        return float(self.rope_theta)

    def rotary_span_for(self, layer_idx: int) -> int:
        factor = 1.0
        if isinstance(self.partial_rotary_factors, list) and layer_idx < len(self.partial_rotary_factors):
            factor = float(self.partial_rotary_factors[layer_idx])
        span = int(round(self.head_dim * factor))
        return span - span % 2

    def shallow_with_layers(self, n: int) -> "Step5Config":
        c = copy.copy(self)
        c.num_hidden_layers = int(n)
        return c


# --------------------------------------------------------------------------- #
# components
# --------------------------------------------------------------------------- #


class Step5RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Zero-centered RMSNorm (vendor inference/model.py: "x/rms(x)*(1+w)",
        # checkpoint weights are centred on zero). The model-adapter loading
        # path swaps instances of this class for _EffectiveRMSNorm after
        # applying (1 + w); both paths then compute exactly the same function.
        variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
        x = x.to(torch.float32) * torch.rsqrt(variance + self.variance_epsilon)
        return (x * (1.0 + self.weight.to(torch.float32))).to(x.dtype)


class _EffectiveRMSNorm(nn.Module):
    """Standard RMSNorm holding the EFFECTIVE weight (1 + gamma already applied
    by the adapter loader). Functionally identical to Step5RMSNorm fed with the
    raw centred checkpoint weight, but keeps the +1 inside the weight tensor so
    downstream folding / smooth scales operate on the true factor.
    """

    def __init__(self, weight: torch.Tensor, eps: float):
        super().__init__()
        self.weight = nn.Parameter(weight.detach().clone())
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
        x = x.to(torch.float32) * torch.rsqrt(variance + self.variance_epsilon)
        return (x * self.weight.to(torch.float32)).to(x.dtype)


class _RoPEMixin:
    def _apply_rope(self, tensor: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        half = self.rotary_span // 2
        cos = self.rope_cos[positions].view(1, 1, -1, half).float()
        sin = self.rope_sin[positions].view(1, 1, -1, half).float()
        real = tensor[..., :half].float()
        imag = tensor[..., half : 2 * half].float()
        rotated = torch.cat((real * cos - imag * sin, real * sin + imag * cos), dim=-1).to(tensor.dtype)
        return torch.cat((rotated, tensor[..., 2 * half :]), dim=-1)


class Step5Attention(_RoPEMixin, nn.Module):
    def __init__(self, config: Step5Config, layer_idx: int, dtype=None, device=None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.kv_heads = config.kv_heads
        self.heads_per_group = self.num_heads // self.kv_heads
        self.scaling = self.head_dim**-0.5
        self.window = config.sliding_window_for(layer_idx)  # vendor: only sliding_attention layers
        self.rotary_span = config.rotary_span_for(layer_idx)
        factory = {"dtype": dtype, "device": device}
        self.q_proj = nn.Linear(config.hidden_size, config.q_dim, bias=False, **factory)
        self.k_proj = nn.Linear(config.hidden_size, config.kv_dim, bias=False, **factory)
        self.v_proj = nn.Linear(config.hidden_size, config.kv_dim, bias=False, **factory)
        self.o_proj = nn.Linear(config.q_dim, config.hidden_size, bias=False, **factory)
        self.q_norm = Step5RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Step5RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        if config.use_head_wise_attn_gate:
            self.g_proj = nn.Linear(config.hidden_size, config.num_attention_heads, bias=False, **factory)
        else:
            self.g_proj = None
        self._is_sparse = config.is_sparse_layer(layer_idx)
        if self._is_sparse:
            self._build_sparse_indexer(config, factory)
        self.register_buffer("rope_cos", torch.empty(0), persistent=False)
        self.register_buffer("rope_sin", torch.empty(0), persistent=False)

    def _build_sparse_indexer(self, config: Step5Config, factory: dict) -> None:
        """Sparse-attention indexer modules (kept for checkpoint/export compatibility;
        consumed by the ported DSA selector when STEP5_DSA=1 and the region count
        exceeds topk; below that threshold selection is a provable no-op).
        """
        sc = config.sparse_config or {}
        proxy_dim = int(sc.get("proxy_dim", 256))
        heads = int(sc.get("sparse_indexer_num_heads", 16))
        self.sparse_indexer_q = nn.Linear(config.hidden_size, heads * proxy_dim, bias=False, **factory)
        self.sparse_indexer_k = nn.Linear(config.hidden_size, proxy_dim, bias=False, **factory)
        self.sparse_indexer_z = nn.Linear(config.hidden_size, proxy_dim, bias=False, **factory)
        self.sparse_indexer_w = nn.Linear(
            config.hidden_size, heads, bias=False, dtype=torch.float32, device=factory.get("device")
        )
        self.sparse_indexer_q_norm = Step5RMSNorm(proxy_dim, eps=config.rms_norm_eps)
        self.sparse_indexer_k_norm = nn.LayerNorm(
            proxy_dim, eps=config.rms_norm_eps, dtype=torch.float32, device=factory.get("device")
        )
        self.register_buffer(
            "ssmax_s", torch.zeros(config.num_attention_heads, dtype=torch.float32, device=factory.get("device"))
        )
        self._idx_proxy = proxy_dim
        self._idx_heads = heads
        self._idx_rope_dim = int(sc.get("sparse_indexer_rope_dim", 32))
        self._idx_use_rope = bool(sc.get("sparse_indexer_use_rope", True))
        self._dsa_topk = int(sc.get("topk", 512))
        self._dsa_region = int(sc.get("region_block_size", 8))
        self.register_buffer("idx_rope_cos", torch.empty(0), persistent=False)
        self.register_buffer("idx_rope_sin", torch.empty(0), persistent=False)

    @torch.no_grad()
    def _dsa_region_mask(self, hidden: torch.Tensor, positions: torch.Tensor):
        """Vendor-faithful DSA region selection mask (inference/kernel.py port).

        Weighted-ReLU indexer scores over per-dim z-softmax region summaries
        (bf16->e4m3 rounded); top-``topk`` complete history regions per query,
        current region force-included. Returns ``[1, H, S, S]`` bool to AND with
        the causal mask, or None when the selection is provably a no-op
        (candidate region count <= topk, i.e. sequences up to topk*region=4096)
        or when disabled via env STEP5_DSA=0.
        """
        if os.environ.get("STEP5_DSA", "1") != "1":
            return None
        region, topk = self._dsa_region, self._dsa_topk
        seq = hidden.shape[0]
        g = self.kv_heads  # provider groups == attention KV groups (vendor invariant)
        heads = self._idx_heads
        if heads % g or g == 0:
            return None
        hpg = heads // g
        d = self._idx_proxy
        nreg = seq // region
        if nreg <= topk:
            return None  # dense-equivalent by construction
        # --- projections, fp32 math like the vendor kernels ---
        q = self.sparse_indexer_q(hidden).float().view(seq, heads, d)
        k = self.sparse_indexer_k(hidden).float().view(seq, 1, d)
        z = self.sparse_indexer_z(hidden).float()
        q = (
            q
            * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + self.sparse_indexer_q_norm.variance_epsilon)
            * self.sparse_indexer_q_norm.weight.float()
        )  # stored as (1+w) by the loader
        kw = self.sparse_indexer_k_norm.weight.float()
        kb = self.sparse_indexer_k_norm.bias.float()
        kmean = k.mean(-1, keepdim=True)
        kvar = k.pow(2).mean(-1, keepdim=True) - kmean.pow(2)  # vendor reduction order
        k = (k - kmean) * torch.rsqrt(kvar + self.sparse_indexer_k_norm.eps) * kw + kb
        # --- indexer rope on the first 2R dims (NEOX pairs, same builder as vendor) ---
        if self._idx_use_rope and self.idx_rope_cos.numel() > 0:
            R = self.idx_rope_cos.shape[-1]
            pos = positions.long()
            cos = self.idx_rope_cos.float()[pos]
            sin = self.idx_rope_sin.float()[pos]

            def _rot(t):
                real, imag = t[..., :R], t[..., R : 2 * R]
                c = cos.view(t.shape[0], *([1] * (t.dim() - 2)), R)
                s = sin.view(t.shape[0], *([1] * (t.dim() - 2)), R)
                return torch.cat((real * c - imag * s, real * s + imag * c, t[..., 2 * R :]), dim=-1)

            q = _rot(q)
            k = _rot(k)
        w = torch.nn.functional.linear(hidden, self.sparse_indexer_w.weight.to(hidden.dtype)).float()
        w = w.view(seq, g, hpg) * float(hpg) ** -0.5
        q8 = q.view(seq, g, hpg, d).to(torch.float8_e4m3fn).to(torch.float32)
        # --- region summaries: element-wise z-softmax-weighted means, e4m3 store ---
        kk = k[:, 0, :][: nreg * region].view(nreg, region, d)
        zz = z[: nreg * region].view(nreg, region, d)
        m = zz.amax(dim=(1, 2), keepdim=True)
        wt = torch.exp(zz - m)
        s = (wt * kk).sum(1) / wt.sum(1).clamp_min(1e-20)
        s8 = s.to(torch.bfloat16).to(torch.float8_e4m3fn).to(torch.float32).transpose(0, 1)
        logits = torch.zeros(g, seq, nreg, device=hidden.device, dtype=torch.float32)
        for gg in range(g):
            acc = torch.zeros(seq, nreg, device=hidden.device, dtype=torch.float32)
            for hh in range(hpg):
                acc = acc + torch.relu(q8[:, gg, hh, :] @ s8) * w[:, gg, hh].unsqueeze(-1)
            logits[gg] = acc
        # --- selection ---
        hist = torch.div(positions.long(), region, rounding_mode="floor").clamp(max=nreg)
        ar = torch.arange(nreg, device=hidden.device).unsqueeze(0)
        cand = ar < hist.unsqueeze(1)
        lg = logits.masked_fill(~cand.unsqueeze(0), float("-inf"))
        sel = torch.topk(lg, topk, dim=-1).indices
        picked = torch.zeros(g, seq, nreg, device=hidden.device, dtype=torch.bool)
        picked.scatter_(2, sel, True)
        picked &= cand.unsqueeze(0)  # drop -inf padding picks beyond hist
        selmask = torch.zeros(g, seq, nreg + 1, device=hidden.device, dtype=torch.bool)
        selmask[:, :, :nreg] = picked
        cur = hist
        selmask.scatter_(2, cur.view(1, seq, 1).expand(g, seq, 1), True)
        tok_region = torch.div(torch.arange(seq, device=hidden.device), region, rounding_mode="floor")
        allowed = selmask[:, :, tok_region]  # [g, S, S]
        allowed = allowed.repeat_interleave(self.num_heads // g, dim=0).unsqueeze(0)
        return allowed

    def build_rope(self, max_position: int, device: torch.device):
        # rope tensors are nn.Module buffers registered via register_buffer()
        # in __init__, which pylint cannot see through:
        # pylint: disable=access-member-before-definition,attribute-defined-outside-init
        if self.rope_cos.numel() == 0:
            cos, sin = _build_rope_cache(
                self.rotary_span,
                self.config.rope_theta_for(self.layer_idx),
                max_position,
                device,
                torch.bfloat16,
                self.config.rope_scaling_for(self.layer_idx),
            )
            self.rope_cos, self.rope_sin = cos, sin
        if self._is_sparse and getattr(self, "idx_rope_cos", None) is not None and self.idx_rope_cos.numel() == 0:
            icos, isin = _build_rope_cache(
                self._idx_rope_dim,
                self.config.rope_theta_for(self.layer_idx),
                max_position,
                device,
                torch.bfloat16,
                self.config.rope_scaling_for(self.layer_idx),
            )
            self.idx_rope_cos, self.idx_rope_sin = icos, isin

    def forward(self, hidden_states: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        seq = hidden_states.shape[0]
        query = self.q_proj(hidden_states).view(1, seq, self.num_heads, self.head_dim).transpose(1, 2)
        key = self.k_proj(hidden_states).view(1, seq, self.kv_heads, self.head_dim).transpose(1, 2)
        value = self.v_proj(hidden_states).view(1, seq, self.kv_heads, self.head_dim).transpose(1, 2)

        query = self.q_norm(query)
        key = self.k_norm(key)
        query = self._apply_rope(query, positions)
        key = self._apply_rope(key, positions)

        key = key.repeat_interleave(self.heads_per_group, dim=1)
        value = value.repeat_interleave(self.heads_per_group, dim=1)

        scores = torch.matmul(query, key.transpose(-1, -2)) * self.scaling  # (1,H,S,S)
        mask = (positions[:, None] >= positions[None, :]).unsqueeze(0).unsqueeze(0)
        if self.window is not None:
            mask = mask & ((positions[:, None] - positions[None, :]) < self.window).unsqueeze(0).unsqueeze(0)
        if self._is_sparse:
            dsa = self._dsa_region_mask(hidden_states, positions)
            if dsa is not None:
                mask = mask & dsa
        scores = scores.masked_fill(~mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
        out = torch.matmul(attn, value)  # (1,H,S,D)
        if self.g_proj is not None:
            # vendor inference/model.py:1635 — per-head SIGMOID gate applied before o_proj
            gate = torch.sigmoid(self.g_proj(hidden_states))  # (S, num_heads)
            out = out * gate.transpose(0, 1).unsqueeze(0).unsqueeze(-1)
        out = out.transpose(1, 2).reshape(1, seq, self.num_heads * self.head_dim)
        return self.o_proj(out.squeeze(0))


def clamped_swiglu(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    activated = torch.nn.functional.silu(gate.float()).clamp(max=limit)
    bounded = up.float().clamp(-limit, limit)
    return (activated * bounded).to(gate.dtype)


class Step5MLP(nn.Module):
    def __init__(self, config: Step5Config, intermediate_size: int, limit: float, dtype=None, device=None):
        super().__init__()
        factory = {"dtype": dtype, "device": device}
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False, **factory)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False, **factory)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False, **factory)
        self.limit = limit

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(clamped_swiglu(self.gate_proj(hidden_states), self.up_proj(hidden_states), self.limit))


class Step5MoE(nn.Module):
    """Sigmoid router + per-expert nn.Linear (unpacked from the stacked 3-D checkpoint),
    with Expert-Parallel (EP) sharding: when torch.distributed is initialized with
    world_size > 1, each rank materializes only its contiguous local expert slice
    (``moe.experts.{global_id}.{gate,up,down}_proj``), and the routed-expert
    contribution is all-reduced across ranks.
    """

    def __init__(self, config: Step5Config, layer_idx: int, dtype=None, device=None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.top_k = config.moe_top_k
        self.scaling_factor = config.moe_router_scaling_factor
        self.renormalize = config.norm_expert_weight
        self.limit = config.swiglu_limit(layer_idx)
        self.n_experts = config.moe_num_experts
        self.ep_size, self.ep_rank, self.expert_start, self.expert_end = resolve_expert_ep_range(self.n_experts)
        factory = {"dtype": dtype, "device": device}
        self.gate = nn.Linear(config.hidden_size, self.n_experts, bias=False, **factory)
        if config.use_moe_router_bias:
            self.router_bias = nn.Parameter(torch.zeros(self.n_experts, dtype=torch.float32, device=device))
        else:
            self.register_buffer(
                "router_bias", torch.zeros(self.n_experts, dtype=torch.float32, device=device), persistent=False
            )
        # full-length ModuleList; non-local slots are None (no params / no quant hook)
        self.experts = nn.ModuleList()
        for i in range(self.n_experts):
            if self.expert_start <= i < self.expert_end:
                exp = nn.Module()
                exp.gate_proj = nn.Linear(config.hidden_size, config.moe_intermediate_size, bias=False, **factory)
                exp.up_proj = nn.Linear(config.hidden_size, config.moe_intermediate_size, bias=False, **factory)
                exp.down_proj = nn.Linear(config.moe_intermediate_size, config.hidden_size, bias=False, **factory)
                self.experts.append(exp)
            else:
                self.experts.append(None)

    def route(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # v8: upcast-roundtrip module call == F.linear(fp32,fp32) bit-for-bit,
        # but goes through nn.Linear.forward so the stats observer records it
        # (post_ln->moe.gate norm-linear subgraph was being skipped).
        _home = self.gate.weight.dtype
        self.gate.float()
        try:
            logits = self.gate(hidden_states.float())
        finally:
            if _home != torch.float32:
                self.gate.to(_home)
        scores = torch.sigmoid(logits) + self.router_bias.view(1, -1)
        top_scores, expert_ids = torch.topk(scores, self.top_k, dim=-1)
        weights = top_scores - self.router_bias[expert_ids]
        if self.renormalize:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return weights * self.scaling_factor, expert_ids

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # DPLayerWise splits calibration data across ranks, so a naive
        # all_reduce over this rank's tokens deadlocks (peer waits on a
        # different shape). Follow the built-in EP pattern (kimi_k3
        # ep_patches): gather the full token set, run local experts over it,
        # all_reduce a globally consistent tensor, then slice back.
        use_dp_ep = self.ep_size > 1 and dist.is_initialized()
        s0 = s1 = 0
        if use_dp_ep:
            from msmodelslim.utils.distributed import DistHelper

            t_local = hidden_states.shape[0]
            len_t = torch.tensor([t_local], dtype=torch.long, device=hidden_states.device)
            len_list = [torch.zeros_like(len_t) for _ in range(self.ep_size)]
            dist.all_gather(len_list, len_t)
            lens = [int(x.item()) for x in len_list]
            r = dist.get_rank()
            s0, s1 = sum(lens[:r]), sum(lens[:r]) + t_local
            hidden_states = torch.cat(DistHelper.gather_variable_shapes(hidden_states), dim=0)

        weights, expert_ids = self.route(hidden_states)  # (B, top_k)
        flat_ids = expert_ids.reshape(-1)
        flat_weights = weights.reshape(-1)
        # Memory: never materialise flat_hidden ([T*top_k, H]) nor a stacked
        # copy of the whole expert table (3 x [E, out, in]); both are O(E)
        # multiples of the layer and OOM a single card. Per-active-expert
        # slices keep the peak at O(max_count * mid) (single-card fix).
        n_rows = flat_ids.shape[0]
        out = torch.zeros(n_rows, hidden_states.shape[-1], dtype=hidden_states.dtype, device=hidden_states.device)
        local = (flat_ids >= self.expert_start) & (flat_ids < self.expert_end)
        if local.any():
            row = torch.nonzero(local, as_tuple=True)[0]  # flat-row ids, orig order
            lid = flat_ids[local] - self.expert_start
            lw = flat_weights[local]
            order = torch.argsort(lid, stable=True)
            s_row = row[order]
            s_lw = lw[order]
            s_lid = lid[order]
            uniq, counts = torch.unique_consecutive(s_lid, return_counts=True)
            starts = counts.cumsum(0) - counts
            # one plain (no-mask) run per active expert: each sorted row
            # belongs to exactly one expert, so no cross-expert summing or
            # run_mask is needed, and scatter-back uses the ORIGINAL flat-row
            # index s_row (fixes the v5.2 expert-sorted-order scatter bug).
            toks = torch.div(s_row, self.top_k, rounding_mode="floor")
            for k in range(int(uniq.shape[0])):
                e = int(uniq[k])
                s = int(starts[k])
                c = int(counts[k])
                exp = self.experts[self.expert_start + e]
                x = hidden_states.index_select(0, toks[s : s + c])
                # F.linear on the (fresh) weight tensors -- like the pre-v7
                # bmm path this bypasses the expert-Linear observer hooks,
                # whose EP sync uses HCCL BROADCAST (unsupported: err 5).
                # v8: real module calls so IterSmooth observer hooks fire
                # (F.linear bypass was silently skipping MoE up-down /
                # norm-linear subgraphs -> GPQA-impacting act quant outliers
                # unsmoothed). Same GEMM, bit-identical weights, dtype parity.
                gate = exp.gate_proj(x)
                up = exp.up_proj(x)
                mid = clamped_swiglu(gate, up, self.limit)
                dn = exp.down_proj(mid)
                val = dn * s_lw[s : s + c].view(-1, 1)
                out.index_copy_(0, s_row[s : s + c], val.to(out.dtype))
        if use_dp_ep:
            dist.all_reduce(out)
        out = out.reshape(-1, self.top_k, hidden_states.shape[-1]).sum(dim=1)
        if use_dp_ep:
            out = out[s0:s1]
        return out.to(hidden_states.dtype)

    def _stacked(self, proj: str) -> torch.Tensor:
        """Stack local experts' ``proj`` weights into [n_local, out, in] (fresh each call
        so processor weight changes are always reflected).
        """
        ws = [getattr(self.experts[i], proj).weight for i in range(self.expert_start, self.expert_end)]
        return torch.stack(ws)  # [n_local, out, in]


class Step5DecoderLayer(nn.Module):
    def __init__(self, config: Step5Config, layer_idx: int, dtype=None, device=None):
        super().__init__()
        self.layer_idx = layer_idx
        self.self_attn = Step5Attention(config, layer_idx, dtype=dtype, device=device)
        self.input_layernorm = Step5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Step5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if config.is_moe_layer(layer_idx):
            self.moe = Step5MoE(config, layer_idx, dtype=dtype, device=device)
            self.share_expert = Step5MLP(
                config, config.share_expert_dim, config.swiglu_limit_shared(layer_idx), dtype=dtype, device=device
            )
            self.mlp = None
        else:
            self.mlp = Step5MLP(
                config, config.intermediate_size, config.swiglu_limit(layer_idx), dtype=dtype, device=device
            )
            self.moe = None
            self.share_expert = None

    def _feed_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.moe is None:
            return self.mlp(hidden_states)
        return self.moe(hidden_states).float() + self.share_expert(hidden_states).float()

    def forward(self, residual: torch.Tensor, positions: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        hidden = self.input_layernorm(residual).to(self.self_attn.q_proj.weight.dtype)
        attn_out = self.self_attn(hidden, positions)
        residual = residual + attn_out.float()
        hidden = self.post_attention_layernorm(residual).to(attn_out.dtype)
        return (residual + self._feed_forward(hidden).float(),)


class Step5Model(nn.Module):
    def __init__(self, config: Step5Config, dtype=None, device=None):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, dtype=dtype or torch.bfloat16, device=device
        )
        self.layers = nn.ModuleList(
            Step5DecoderLayer(config, i, dtype=dtype, device=device) for i in range(config.num_hidden_layers)
        )
        self.norm = Step5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def build_rope(self, device: torch.device, max_position: int):
        for layer in self.layers:
            layer.self_attn.build_rope(max_position, device)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.ndim == 3:
            hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])
        seq_len = hidden_states.shape[0]
        positions = torch.arange(seq_len, device=hidden_states.device)
        residual = hidden_states.float()
        for layer in self.layers:
            (residual,) = layer(residual, positions)
        norm_input = residual.to(self.embed_tokens.weight.dtype) if self.config.fp32_residual_connection else residual
        return self.norm(norm_input)


class Step5ForCausalLM(nn.Module):
    def __init__(self, config: Step5Config, dtype=None, device=None):
        super().__init__()
        self.config = config
        self.model = Step5Model(config, dtype=dtype, device=device)
        self.lm_head = nn.Linear(
            config.hidden_size, config.vocab_size, bias=False, dtype=dtype or torch.bfloat16, device=device
        )

    def build_rope(self, device: torch.device, max_position: int = 4096):
        self.model.build_rope(device, max_position)

    def forward(
        self, input_ids: Optional[torch.Tensor] = None, inputs_embeds: Optional[torch.Tensor] = None, **kwargs
    ) -> torch.Tensor:
        if inputs_embeds is None:
            hidden = self.model.embed_tokens(input_ids)
        else:
            hidden = inputs_embeds
        return self.lm_head(self.model(hidden))


class Step5VLConfig:
    def __init__(self, top_cfg: dict):
        self.top_cfg = top_cfg
        self.text_config = Step5Config(top_cfg["text_config"], top_cfg)
        self.vision_config = top_cfg.get("vision_config") or {}
        self.image_token_id = top_cfg.get("image_token_id", -1)
        self.projector_bias = top_cfg.get("projector_bias", False)


class Step5ForConditionalGeneration(nn.Module):
    """VLM wrapper. For quantization round 1 the text decoder is the quantized
    path; the vision tower is built for structural completeness and weight
    loading (its linear layers can be quantized too if visited).
    """

    def __init__(self, config: Step5VLConfig, dtype=None, device=None):
        super().__init__()
        self.config = config
        text = config.text_config
        self.model = Step5Model(text, dtype=dtype, device=device)
        self.lm_head = nn.Linear(
            text.hidden_size, text.vocab_size, bias=False, dtype=dtype or torch.bfloat16, device=device
        )
        self.vision_model = None
        self.vit_large_projector = None

    def build_rope(self, device: torch.device, max_position: int = 4096):
        self.model.build_rope(device, max_position)

    def build_vision(self):
        """Build the vision tower + projector structure (weights loaded separately)."""
        if self.vision_model is not None:
            return
        from .vision import Step5VisionEncoder

        vc = dict(self.config.vision_config)
        vc.setdefault("num_channels", 3)
        vc.setdefault("layer_norm_eps", 1e-5)
        vc.setdefault("mlp_ratio", 8960 / 1536)
        dev = next(self.parameters()).device if any(True for _ in self.parameters()) else None
        self.vision_model = Step5VisionEncoder(vc).to(device=dev, dtype=torch.bfloat16)
        width = int(self.config.vision_config.get("width", 1536))
        self.vit_large_projector = nn.Linear(
            width * 4, self.config.text_config.hidden_size, bias=self.config.projector_bias, dtype=torch.bfloat16
        ).to(device=dev)

    def _process_image_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Mirror of vllm step3_vl._process_image_features: encoder out ->
        vit_downsampler1/2 (Conv2d stride-2 chain) -> vit_large_projector.
        Projector output is injected VERBATIM into the residual stream (no post
        scaling/LN), so under quarot the projector weight is baked to R^T·W
        (adapter get_rotate_map pre_run left_rot) and image embeds arrive in
        the rotated stream basis already.
        """
        feats = self.vision_model(pixel_values)  # [B, P, width]
        bsz, n_patch, width = feats.shape
        hw = int(n_patch**0.5)
        if hw * hw != n_patch:
            raise ValueError(f"patch count {n_patch} is not a square grid")
        feats = feats.permute(0, 2, 1).reshape(bsz, width, hw, hw)
        feats = self.vision_model.vit_downsampler1(feats)
        feats = self.vision_model.vit_downsampler2(feats)
        c = feats.size(1)
        feats = feats.reshape(bsz, c, -1).permute(0, 2, 1)
        img = self.vit_large_projector(feats)  # [B, N', hidden]
        return img.reshape(-1, img.shape[-1])  # [sum_img_tok, hidden]

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            hidden = self.model.embed_tokens(input_ids)
            if pixel_values is not None and self.vision_model is not None:
                img_embeds = self._process_image_features(pixel_values.to(hidden.dtype))
                mask = input_ids == self.config.image_token_id
                hidden = hidden.clone()
                if int(mask.sum().item()) != img_embeds.shape[0]:
                    raise ValueError(
                        f"image token slots {int(mask.sum().item())} != image embeds {img_embeds.shape[0]}"
                    )
                hidden[mask] = img_embeds.to(hidden.dtype)
        else:
            hidden = inputs_embeds
        return self.lm_head(self.model(hidden))
