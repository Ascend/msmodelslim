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

import math
from typing import Any, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from msmodelslim.model.common.utils import resolve_expert_ep_range
from msmodelslim.utils.logging import get_logger

from .loop import build_attention_masks


def has_indexer(config, layer_idx: int) -> bool:
    """Full indexer layers own Top-K. Shared layers reuse the previous full layer."""
    indexer_types = getattr(config, "indexer_types", None)
    if indexer_types is None:
        return True
    if layer_idx < 0:
        return False
    if layer_idx >= len(indexer_types):
        # ``indexer_types`` only describes the physical stack. NextN/MTP layers
        # live past it in the checkpoint and always carry a full indexer.
        base = int(getattr(config, "num_hidden_layers", len(indexer_types)))
        nextn = int(getattr(config, "num_nextn_predict_layers", 0) or 0)
        return base <= layer_idx < base + nextn
    kind = indexer_types[layer_idx]
    if isinstance(kind, str) and kind.lower() in ("s", "shared"):
        return False
    return True


def is_sparse_mlp(config, layer_idx: int) -> bool:
    mlp_types = getattr(config, "mlp_layer_types", None)
    if mlp_types is not None and layer_idx < len(mlp_types):
        return mlp_types[layer_idx] == "sparse"
    first_dense = getattr(config, "first_k_dense_replace", 0) or 0
    return layer_idx >= int(first_dense)


def n_routed_experts(config) -> int:
    count = getattr(config, "n_routed_experts", None)
    if count is None:
        count = getattr(config, "num_local_experts", None)
    if not isinstance(count, int) or count < 1:
        raise ValueError("GLM-5.4 config needs n_routed_experts or num_local_experts.")
    return count


def expert_ep_range(config) -> Tuple[int, int, int, int]:
    return resolve_expert_ep_range(n_routed_experts(config))


def _move_tree(value: Any, device: torch.device, dtype: torch.dtype) -> Any:
    if torch.is_tensor(value):
        if value.is_floating_point():
            return value.to(device=device, dtype=dtype)
        return value.to(device=device)
    if isinstance(value, tuple):
        return tuple(_move_tree(item, device, dtype) for item in value)
    if isinstance(value, dict):
        return {key: _move_tree(item, device, dtype) for key, item in value.items()}
    return value


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        original_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * hidden_states).to(original_dtype)


class IndexerLayerNorm(nn.LayerNorm):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        normalized = F.layer_norm(
            hidden_states.float(),
            self.normalized_shape,
            self.weight.float(),
            self.bias.float(),
            self.eps,
        )
        return normalized.to(hidden_states.dtype)


class IndexerWeightsProjection(nn.Linear):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden_states.float(), self.weight.float())


def normalized_hadamard(hidden_states: torch.Tensor) -> torch.Tensor:
    """Orthonormal Hadamard via an FP32 butterfly. Width must be a power of two."""
    width = hidden_states.shape[-1]
    if width < 1 or (width & (width - 1)) != 0:
        raise ValueError(f"Indexer Hadamard width must be a power of two, got {width}.")
    values = hidden_states.float()
    stride = 1
    while stride < width:
        pairs = values.reshape(*hidden_states.shape[:-1], -1, 2, stride)
        left, right = pairs.unbind(-2)
        values = torch.stack((left + right, left - right), dim=-2).reshape_as(hidden_states)
        stride *= 2
    return (values * width**-0.5).to(hidden_states.dtype)


def apply_rotary_pos_emb_interleave(query, key, cos, sin, unsqueeze_dim: int = 1):
    cos = cos[..., : cos.shape[-1] // 2].unsqueeze(unsqueeze_dim)
    sin = sin[..., : sin.shape[-1] // 2].unsqueeze(unsqueeze_dim)
    q_even, q_odd = query[..., 0::2], query[..., 1::2]
    k_even, k_odd = key[..., 0::2], key[..., 1::2]
    # Same layout as GlmLoop: concatenate the rotated even/odd halves. Do not re-interleave.
    query = torch.cat((q_even * cos - q_odd * sin, q_odd * cos + q_even * sin), dim=-1)
    key = torch.cat((k_even * cos - k_odd * sin, k_odd * cos + k_even * sin), dim=-1)
    return query, key


class RotaryEmbedding(nn.Module):
    """Interleaved MRoPE. Section sum must equal ``qk_rope_head_dim // 2``."""

    def __init__(self, config):
        super().__init__()
        rope_parameters = getattr(config, "rope_parameters", None) or {}
        theta = float(rope_parameters.get("rope_theta", getattr(config, "rope_theta", 10000.0)))
        rope_dim = int(config.qk_rope_head_dim)
        half = rope_dim // 2
        inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float) / rope_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        section = rope_parameters.get("mrope_section", [8, 12, 12])
        if sum(section) != half:
            section = [half, 0, 0]
        self.register_buffer("mrope_axes", self.compute_mrope_axes(section), persistent=False)
        self.attention_scaling = 1.0

    @staticmethod
    def compute_mrope_axes(mrope_section) -> torch.Tensor:
        remaining = list(mrope_section)
        axes = []
        for pair in range(sum(remaining)):
            axis = pair % 3
            while remaining[axis] == 0:
                axis = (axis + 1) % 3
            axes.append(axis)
            remaining[axis] -= 1
        return torch.tensor(axes, dtype=torch.long)

    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor):
        if position_ids.ndim == 1:
            position_ids = position_ids.unsqueeze(0)
        if position_ids.ndim == 2:
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
        elif position_ids.shape[0] == 4:
            position_ids = position_ids[-3:]
        freqs = position_ids[..., None].float() * self.inv_freq.to(device=hidden_states.device, dtype=torch.float)
        axes = self.mrope_axes.to(device=freqs.device).view(1, 1, 1, -1).expand(1, *freqs.shape[1:])
        angles = freqs.gather(0, axes).squeeze(0)
        cos = torch.cat((angles.cos(), angles.cos()), dim=-1) * self.attention_scaling
        sin = torch.cat((angles.sin(), angles.sin()), dim=-1) * self.attention_scaling
        return cos.to(dtype=hidden_states.dtype), sin.to(dtype=hidden_states.dtype)


class Indexer(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = int(config.index_n_heads)
        self.head_dim = int(config.index_head_dim)
        self.qk_rope_head_dim = int(config.qk_rope_head_dim)
        self.index_topk = int(config.index_topk)
        self.softmax_scale = self.head_dim**-0.5
        self.wq_b = nn.Linear(config.q_lora_rank, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(config.hidden_size, self.head_dim, bias=False)
        self.k_norm = IndexerLayerNorm(self.head_dim, eps=1e-6)
        self.weights_proj = IndexerWeightsProjection(config.hidden_size, self.n_heads, bias=False)

    def forward(self, hidden_states, q_resid, position_embeddings, attention_mask):
        batch, seq_len, _ = hidden_states.shape
        cos, sin = position_embeddings
        query = self.wq_b(q_resid).view(batch, seq_len, self.n_heads, self.head_dim)
        q_rot, q_pass = torch.split(query, [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim], dim=-1)
        key = self.k_norm(self.wk(hidden_states)).unsqueeze(2)
        k_rot, k_pass = torch.split(key, [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim], dim=-1)
        q_rot, k_rot = apply_rotary_pos_emb_interleave(q_rot, k_rot, cos, sin, unsqueeze_dim=2)
        query = normalized_hadamard(torch.cat((q_rot, q_pass), dim=-1))
        key = normalized_hadamard(torch.cat((k_rot, k_pass), dim=-1).squeeze(2))
        scores = F.relu(torch.matmul(query.float(), key.transpose(-1, -2).float().unsqueeze(1)) * self.softmax_scale)
        weights = self.weights_proj(hidden_states) * (self.n_heads**-0.5)
        index_scores = torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)
        index_scores = index_scores + attention_mask
        topk = min(self.index_topk, index_scores.shape[-1])
        return index_scores.topk(topk, dim=-1).indices


class Attention(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = int(config.hidden_size)
        self.num_heads = int(config.num_attention_heads)
        self.qk_rope_head_dim = int(config.qk_rope_head_dim)
        self.qk_nope_head_dim = int(config.qk_nope_head_dim)
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = int(config.v_head_dim)
        self.kv_lora_rank = int(config.kv_lora_rank)
        self.scaling = self.qk_head_dim**-0.5
        bias = bool(getattr(config, "attention_bias", False))
        self.q_a_proj = nn.Linear(self.hidden_size, config.q_lora_rank, bias=bias)
        self.q_a_layernorm = RMSNorm(config.q_lora_rank, eps=config.rms_norm_eps)
        self.q_b_proj = nn.Linear(config.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(self.hidden_size, self.kv_lora_rank + self.qk_rope_head_dim, bias=bias)
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank, self.num_heads * (self.qk_nope_head_dim + self.v_head_dim), bias=False
        )
        self.o_proj = nn.Linear(self.num_heads * self.v_head_dim, self.hidden_size, bias=bias)
        self.indexer = Indexer(config, layer_idx) if has_indexer(config, layer_idx) else None

    def expand_kv(self, kv_nope: torch.Tensor, k_rot: torch.Tensor):
        batch, _, seq_len, _ = kv_nope.shape
        projected = self.kv_b_proj(kv_nope).squeeze(1)
        projected = projected.view(batch, seq_len, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
        projected = projected.transpose(1, 2)
        k_nope, value_states = torch.split(projected, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k_rot = k_rot.expand(-1, k_nope.shape[1], -1, -1)
        key_states = torch.cat((k_nope, k_rot), dim=-1)
        return key_states, value_states

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor,
        prev_topk_indices: Optional[torch.Tensor] = None,
        loop_prefix_key_values: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        loop_window_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        del kwargs
        batch, seq_len, _ = hidden_states.shape
        q_resid = self.q_a_layernorm(self.q_a_proj(hidden_states))
        query = self.q_b_proj(q_resid).view(batch, seq_len, self.num_heads, self.qk_head_dim).transpose(1, 2)
        q_pass, q_rot = torch.split(query, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        kv_latent = self.kv_a_proj_with_mqa(hidden_states)
        kv_pass, k_rot = torch.split(kv_latent, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        k_pass = self.kv_a_layernorm(kv_pass).view(batch, 1, seq_len, self.kv_lora_rank)
        k_rot = k_rot.view(batch, 1, seq_len, self.qk_rope_head_dim)
        cos, sin = position_embeddings
        q_rot, k_rot = apply_rotary_pos_emb_interleave(q_rot, k_rot, cos, sin, unsqueeze_dim=1)
        query = torch.cat((q_pass, q_rot), dim=-1)
        key_states, value_states = self.expand_kv(k_pass, k_rot)
        compressed_kv = (k_pass, k_rot)

        if loop_prefix_key_values is None and self.indexer is not None:
            topk_indices = self.indexer(hidden_states, q_resid, position_embeddings, attention_mask[:, 0])
        else:
            if prev_topk_indices is None:
                raise ValueError("Shared or later-cycle attention requires cycle-0 Top-K.")
            topk_indices = prev_topk_indices

        index_mask = torch.ones(batch, 1, seq_len, key_states.shape[-2], dtype=torch.bool, device=hidden_states.device)
        index_mask.scatter_(-1, topk_indices.long().unsqueeze(1), False)
        min_value = torch.finfo(hidden_states.dtype).min
        prefix_mask = attention_mask.masked_fill(index_mask, min_value)
        if loop_prefix_key_values is not None:
            prefix_keys, prefix_values = self.expand_kv(*loop_prefix_key_values)
            key_states = torch.cat((prefix_keys, key_states), dim=-2)
            value_states = torch.cat((prefix_values, value_states), dim=-2)
            prefix_mask = torch.cat((prefix_mask, loop_window_mask), dim=-1)

        attn_weights = torch.matmul(query, key_states.transpose(-1, -2)) * self.scaling
        attn_weights = attn_weights + prefix_mask
        attn_weights = torch.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        attn_output = self.o_proj(attn_output)
        return attn_output, topk_indices, compressed_kv


class MLP(nn.Module):
    def __init__(self, config, intermediate_size: Optional[int] = None):
        super().__init__()
        intermediate = config.intermediate_size if intermediate_size is None else intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size, intermediate, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, config.hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.gate_proj(hidden_states))
        return self.down_proj(gate * self.up_proj(hidden_states))


class TopkRouter(nn.Linear):
    def __init__(self, config):
        experts = n_routed_experts(config)
        super().__init__(config.hidden_size, experts, bias=False)
        self.top_k = int(config.num_experts_per_tok)
        self.routed_scaling_factor = float(getattr(config, "routed_scaling_factor", 1.0))
        self.e_score_correction_bias = nn.Parameter(torch.zeros(experts, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor):
        hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])
        scores = F.linear(hidden_states.float(), self.weight.float()).sigmoid()
        topk_indices = (scores + self.e_score_correction_bias).topk(self.top_k, dim=-1, sorted=False).indices
        topk_weights = scores.gather(1, topk_indices)
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
        return topk_weights * self.routed_scaling_factor, topk_indices


class MoE(nn.Module):
    """Mixture-of-Experts with optional Expert-Parallel (DP+EP) execution.

    Expert ids keep their global numbering; only ``[experts_start_idx,
    experts_end_idx)`` are materialized on this rank (others are ``None``).
    When the process group has more than one rank the forward gathers tokens
    from every rank, runs the global router, computes only local experts,
    all-reduces their outputs and slices this rank's tokens back. With a single
    rank the original single-card behaviour is preserved.
    """

    def __init__(self, config, layer_idx: int = -1):
        super().__init__()
        total_experts = n_routed_experts(config)
        ep_size, ep_rank, expert_start, expert_end = expert_ep_range(config)
        self.n_routed_experts = total_experts
        self.ep_size = ep_size
        self.ep_rank = ep_rank
        self.experts_start_idx = expert_start
        self.experts_end_idx = expert_end
        self.layer_idx = layer_idx
        self.gate = TopkRouter(config)
        self.experts = nn.ModuleList(
            [
                MLP(config, intermediate_size=config.moe_intermediate_size) if expert_start <= i < expert_end else None
                for i in range(total_experts)
            ]
        )
        shared = int(getattr(config, "n_shared_experts", 1) or 1)
        self.shared_experts = MLP(config, intermediate_size=config.moe_intermediate_size * shared)
        if ep_size > 1:
            local_experts = expert_end - expert_start
            get_logger().info(
                "[EP_CHECK] rank=%s ep_rank=%s ep_size=%s layer=%s total_experts=%s "
                "local_experts=%s expert_range=[%s,%s) non_local_experts=%s",
                ep_rank,
                ep_rank,
                ep_size,
                layer_idx,
                total_experts,
                local_experts,
                expert_start,
                expert_end,
                total_experts - local_experts,
            )

    def _gather_tokens(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """Gather unequal DP batches without routing padding tokens through the experts."""
        count = torch.tensor([tokens.size(0)], dtype=torch.long, device=tokens.device)
        sizes = [torch.empty_like(count) for _ in range(self.ep_size)]
        dist.all_gather(sizes, count)
        lengths = torch.cat(sizes).tolist()
        padding = max(lengths) - tokens.size(0)
        padded = F.pad(tokens, (0, 0, 0, padding)) if padding else tokens.contiguous()
        parts = [torch.empty_like(padded) for _ in range(self.ep_size)]
        dist.all_gather(parts, padded)
        return torch.cat([part[:n] for part, n in zip(parts, lengths)]), sum(lengths[: self.ep_rank])

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        local_count = flat.size(0)
        if self.ep_size > 1:
            flat, start_pos = self._gather_tokens(flat)
        weights, indices = self.gate(flat)
        mixed = torch.zeros_like(flat, dtype=torch.float32)
        with torch.no_grad():
            # Avoid a [global tokens, top-k, all experts] one-hot allocation on every rank.
            hit = torch.unique(indices)
            local_hit = hit[(hit >= self.experts_start_idx) & (hit < self.experts_end_idx)]
        for expert_idx in local_hit.tolist():
            top_pos, token_idx = torch.where(indices.T == expert_idx)
            current = self.experts[expert_idx](flat[token_idx])
            current = current * weights[token_idx, top_pos, None]
            mixed.index_add_(0, token_idx, current.float())

        if self.ep_size > 1:
            dist.all_reduce(mixed)
            mixed = mixed.narrow(0, start_pos, local_count)

        return mixed.to(flat.dtype).view_as(hidden_states) + self.shared_experts(hidden_states)


class DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.self_attn = Attention(config, layer_idx)
        self.mlp = MoE(config, layer_idx=layer_idx) if is_sparse_mlp(config, layer_idx) else MLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, hidden_states: torch.Tensor, **kwargs):
        device = self.input_layernorm.weight.device
        hidden_states = hidden_states.to(device=device)
        kwargs = _move_tree(kwargs, device, hidden_states.dtype)
        residual = hidden_states
        attn_output, topk_indices, key_values = self.self_attn(self.input_layernorm(hidden_states), **kwargs)
        hidden_states = residual + attn_output
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states, topk_indices, key_values


class DampGate(nn.Linear):
    def __init__(self, config):
        super().__init__(config.hidden_size, 1, bias=True)
        cycles = int(config.loop_cycles)
        self.loop_cycles = cycles
        with torch.no_grad():
            self.weight.zero_()
            if cycles > 1:
                self.bias.fill_(-math.log(cycles - 1))
            else:
                self.bias.zero_()


class VisionMLP(nn.Module):
    """Vision SwiGLU. A positive ``swiglu_limit`` clamps the projections."""

    def __init__(self, hidden_size: int, intermediate_size: int, bias: bool, swiglu_limit):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=bias)
        self.swiglu_limit = swiglu_limit

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(hidden_states)
        up = self.up_proj(hidden_states)
        limit = self.swiglu_limit
        if limit is not None and limit > 0:
            gate = gate.clamp(max=limit)
            up = up.clamp(min=-limit, max=limit)
        return self.down_proj(F.silu(gate) * up)


def _vision_rotate_half(hidden_states: torch.Tensor) -> torch.Tensor:
    half = hidden_states.shape[-1] // 2
    return torch.cat((-hidden_states[..., half:], hidden_states[..., :half]), dim=-1)


class VisionAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_heads = int(config.num_heads)
        self.head_dim = int(config.hidden_size) // self.num_heads
        bias = bool(config.attention_bias)
        self.qkv = nn.Linear(config.hidden_size, config.hidden_size * 3, bias=bias)
        self.proj = nn.Linear(config.hidden_size, config.hidden_size, bias=bias)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.scaling = self.head_dim**-0.5

    def forward(self, hidden_states, cu_seqlens, position_embeddings):
        seq_len = hidden_states.shape[0]
        query, key, value = (
            self.qkv(hidden_states).reshape(seq_len, 3, self.num_heads, self.head_dim).permute(1, 0, 2, 3).unbind(0)
        )
        query, key = self.q_norm(query), self.k_norm(key)
        cos, sin = position_embeddings
        cos = cos.unsqueeze(-2).float()
        sin = sin.unsqueeze(-2).float()
        query = (query.float() * cos) + (_vision_rotate_half(query.float()) * sin)
        key = (key.float() * cos) + (_vision_rotate_half(key.float()) * sin)
        outputs = []
        for start, end in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist()):
            q = query[start:end].transpose(0, 1).unsqueeze(0)
            k = key[start:end].transpose(0, 1).unsqueeze(0)
            v = value[start:end].transpose(0, 1).unsqueeze(0)
            weights = torch.matmul(q, k.transpose(-1, -2)) * self.scaling
            weights = torch.softmax(weights, dim=-1, dtype=torch.float32).to(v.dtype)
            chunk = torch.matmul(weights, v).squeeze(0).transpose(0, 1)
            outputs.append(chunk.reshape(end - start, -1))
        return self.proj(torch.cat(outputs, dim=0))


class VisionBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.norm1 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norm2 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attn = VisionAttention(config)
        self.mlp = VisionMLP(
            config.hidden_size,
            config.intermediate_size,
            bool(config.attention_bias),
            config.swiglu_limit,
        )

    def forward(self, hidden_states, cu_seqlens, position_embeddings):
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states), cu_seqlens, position_embeddings)
        return hidden_states + self.mlp(self.norm2(hidden_states))


class VisionPatchMerger(nn.Module):
    """Projects merged patches into the text residual. Only ``down_proj`` is rotated."""

    def __init__(self, dim: int, context_dim: int, swiglu_limit, norm_eps: float):
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        self.post_projection_norm = nn.LayerNorm(dim, eps=norm_eps)
        self.gate_proj = nn.Linear(dim, context_dim, bias=False)
        self.up_proj = nn.Linear(dim, context_dim, bias=False)
        self.down_proj = nn.Linear(context_dim, dim, bias=False)
        self.act1 = nn.GELU()
        self.swiglu_limit = swiglu_limit

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.act1(self.post_projection_norm(self.proj(hidden_states)))
        gate = self.gate_proj(hidden_states)
        up = self.up_proj(hidden_states)
        limit = self.swiglu_limit
        if limit is not None and limit > 0:
            gate = gate.clamp(max=limit)
            up = up.clamp(min=-limit, max=limit)
        return self.down_proj(F.silu(gate) * up)


class VisionRotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        head_dim = int(config.hidden_size) // int(config.num_heads)
        spatial_dim = head_dim // 2
        theta = float((getattr(config, "rope_parameters", None) or {}).get("rope_theta", 10000.0))
        inv_freq = 1.0 / (theta ** (torch.arange(0, spatial_dim, 2, dtype=torch.float) / spatial_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, hidden_states, position_ids):
        freqs = position_ids[..., None].float() * self.inv_freq.to(device=hidden_states.device)
        cos = freqs.cos()
        sin = freqs.sin()
        cos = torch.cat([torch.cat([cos[0], cos[1]], dim=-1)] * 2, dim=-1)
        sin = torch.cat([torch.cat([sin[0], sin[1]], dim=-1)] * 2, dim=-1)
        return cos.to(hidden_states.dtype), sin.to(hidden_states.dtype)


class VisionPatchEmbed(nn.Module):
    """Checkpoint key is ``visual.patch_embed.proj``."""

    def __init__(self, config):
        super().__init__()
        kernel = (int(config.temporal_patch_size), int(config.patch_size), int(config.patch_size))
        self.proj = nn.Conv3d(int(config.in_channels), int(config.hidden_size), kernel_size=kernel, stride=kernel)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        # Processors pass flattened patches. The conv still sees one temporal-spatial patch.
        pixels = pixels.view(
            -1,
            self.proj.in_channels,
            self.proj.kernel_size[0],
            self.proj.kernel_size[1],
            self.proj.kernel_size[2],
        )
        return self.proj(pixels.to(dtype=self.proj.weight.dtype)).flatten(1)


class VisionModel(nn.Module):
    """Reduced GlmLoop vision tower: patch embed, blocks, merge, merger."""

    def __init__(self, config):
        super().__init__()
        self.spatial_merge_size = int(config.spatial_merge_size)
        self.patch_size = int(config.patch_size)
        self.temporal_patch_size = int(config.temporal_patch_size)
        self.in_channels = int(config.in_channels)
        self.out_hidden_size = int(config.out_hidden_size)
        self.patch_embed = VisionPatchEmbed(config)
        self.rotary_pos_emb = VisionRotaryEmbedding(config)
        self.blocks = nn.ModuleList([VisionBlock(config) for _ in range(int(config.depth))])
        self.post_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.downsample = nn.Conv2d(
            config.hidden_size,
            config.out_hidden_size,
            kernel_size=self.spatial_merge_size,
            stride=self.spatial_merge_size,
        )
        self.merger = VisionPatchMerger(
            config.out_hidden_size,
            config.projection_intermediate_size,
            config.swiglu_limit,
            config.rms_norm_eps,
        )

    def forward(self, pixels: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        hidden = self.patch_embed(pixels)
        merge = self.spatial_merge_size
        coords = []
        lengths = []
        for temporal, height, width in grid_thw.tolist():
            height_ids = torch.arange(height).view(height, 1).expand(height, width)
            width_ids = torch.arange(width).view(1, width).expand(height, width)
            height_ids = (
                height_ids.reshape(height // merge, merge, width // merge, merge).permute(0, 2, 1, 3).reshape(-1)
            )
            width_ids = width_ids.reshape(height // merge, merge, width // merge, merge).permute(0, 2, 1, 3).reshape(-1)
            pair = torch.stack((height_ids, width_ids), dim=0).repeat(int(temporal), 1)
            coords.append(pair)
            lengths.append(int(temporal) * int(height) * int(width))
        position_ids = torch.cat(coords, dim=1).to(hidden.device)
        position_embeddings = self.rotary_pos_emb(hidden, position_ids)
        cu_seqlens = torch.tensor([0, *lengths], device=hidden.device).cumsum(0)
        for block in self.blocks:
            hidden = block(hidden, cu_seqlens, position_embeddings)
        hidden = self.post_layernorm(hidden)
        hidden = hidden.view(-1, merge, merge, hidden.shape[-1]).permute(0, 3, 1, 2)
        hidden = self.downsample(hidden).flatten(1)
        return self.merger(hidden)


def _attach_mtp_layer(config, layer_idx: int) -> DecoderLayer:
    layer = DecoderLayer(config, layer_idx)
    hidden = int(config.hidden_size)
    layer.add_module("enorm", RMSNorm(hidden, eps=config.rms_norm_eps))
    layer.add_module("hnorm", RMSNorm(hidden, eps=config.rms_norm_eps))
    layer.add_module("eh_proj", nn.Linear(hidden * 2, hidden, bias=False))
    layer.add_module("embed_tokens", nn.Embedding(config.vocab_size, hidden, padding_idx=config.pad_token_id))
    layer.add_module("shared_head", nn.Module())
    layer.shared_head.norm = RMSNorm(hidden, eps=config.rms_norm_eps)
    layer.shared_head.head = nn.Linear(hidden, config.vocab_size, bias=False)
    return layer


class GlmLoopTextModel(nn.Module):
    """Skeleton language model.

    ``forward`` only evaluates layer 0 so the layer-wise runner can capture the
    first hidden state. The adapter schedules the remaining layers and loop cycles.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        layers = [DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        extra = 0
        if getattr(config, "include_nextn_quant", False):
            extra = int(getattr(config, "num_nextn_predict_layers", 0) or 0)
        layers.extend(_attach_mtp_layer(config, config.num_hidden_layers + offset) for offset in range(extra))
        self.layers = nn.ModuleList(layers)
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(config)
        self.loop_damp_gates = nn.ModuleList(DampGate(config) for _ in range(int(config.loop_cycles)))

    def prepare_inputs(
        self,
        input_ids=None,
        inputs_embeds=None,
        position_ids=None,
        attention_mask=None,
        image_grid_thw=None,
        video_grid_thw=None,
        mm_token_type_ids=None,
        spatial_merge_size=None,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        position_ids = resolve_language_position_ids(
            input_ids,
            position_ids,
            attention_mask,
            image_grid_thw,
            video_grid_thw,
            mm_token_type_ids,
            spatial_merge_size,
        )
        if position_ids is None:
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)
            position_ids = position_ids.unsqueeze(0).expand(inputs_embeds.shape[0], -1)
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        window = int(getattr(self.config, "loop_swa_window", 128))
        causal, window_mask = build_attention_masks(inputs_embeds, window, padding_mask=attention_mask)
        return inputs_embeds, position_embeddings, causal, window_mask

    def forward(
        self,
        input_ids=None,
        inputs_embeds=None,
        position_ids=None,
        attention_mask=None,
        image_grid_thw=None,
        video_grid_thw=None,
        mm_token_type_ids=None,
        spatial_merge_size=None,
        **kwargs,
    ):
        del kwargs
        inputs_embeds, position_embeddings, causal, window_mask = self.prepare_inputs(
            input_ids,
            inputs_embeds,
            position_ids,
            attention_mask,
            image_grid_thw,
            video_grid_thw,
            mm_token_type_ids,
            spatial_merge_size,
        )
        return self.layers[0](
            inputs_embeds,
            attention_mask=causal,
            position_embeddings=position_embeddings,
            loop_window_mask=window_mask,
            prev_topk_indices=None,
        )


class GlmLoopModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.language_model = GlmLoopTextModel(config)
        vision_config = getattr(config, "vision_config", None)
        if vision_config is not None:
            self.visual = VisionModel(vision_config)


def _placeholder_masks(input_ids, image_token_id, video_start_token_id, video_end_token_id):
    image_tokens = input_ids == image_token_id
    in_video = (input_ids == video_start_token_id).cumsum(-1) > (input_ids == video_end_token_id).cumsum(-1)
    return image_tokens & ~in_video, image_tokens & in_video


def _scatter_features(embeds, mask, features):
    placeholder_count = int(mask.sum())
    if features is None or placeholder_count == 0:
        return embeds
    feature_count = int(features.shape[0])
    if feature_count != placeholder_count:
        raise ValueError(
            f"Vision features ({feature_count}) do not match placeholder tokens ({placeholder_count}). "
            "config.image_token_id must be the processor image token, and each placeholder must "
            "correspond to one vision output."
        )
    mask = mask.unsqueeze(-1)
    return embeds.masked_scatter(mask, features.to(device=embeds.device, dtype=embeds.dtype))


def _modality_spans(token_types: torch.Tensor):
    values = token_types.tolist()
    spans = []
    start = 0
    for index in range(1, len(values) + 1):
        if index == len(values) or values[index] != values[start]:
            spans.append((int(values[start]), start, index))
            start = index
    return spans


def _vision_token_positions(start_position: int, grid_thw: torch.Tensor, spatial_merge_size: int, device):
    """T/H/W positions of one image or video grid after spatial merge, offset by ``start_position``."""
    grid_t = int(grid_thw[0])
    grid_h = int(grid_thw[1]) // spatial_merge_size
    grid_w = int(grid_thw[2]) // spatial_merge_size
    temporal = torch.arange(grid_t, device=device)
    height = torch.arange(grid_h, device=device) + start_position
    width = torch.arange(grid_w, device=device) + start_position
    time_grid, height_grid, width_grid = torch.meshgrid(temporal, height, width, indexing="ij")
    positions = torch.stack((time_grid, height_grid, width_grid), dim=0).reshape(3, -1)
    positions = positions.clone()
    positions[0] += start_position
    return positions


def language_mrope_positions(
    input_ids: torch.Tensor,
    mm_token_type_ids: torch.Tensor,
    spatial_merge_size: int,
    image_grid_thw: Optional[torch.Tensor] = None,
    video_grid_thw: Optional[torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Positions of shape ``(3, batch, sequence)``. Text shares one index; vision uses T/H/W."""
    if video_grid_thw is not None:
        video_grid_thw = torch.repeat_interleave(video_grid_thw, video_grid_thw[:, 0], dim=0).clone()
        video_grid_thw[:, 0] = 1
    position_ids = torch.zeros(
        3, input_ids.shape[0], input_ids.shape[1], dtype=input_ids.dtype, device=input_ids.device
    )
    grid_iters = {
        1: iter(image_grid_thw) if image_grid_thw is not None else None,
        2: iter(video_grid_thw) if video_grid_thw is not None else None,
    }
    for batch_idx in range(input_ids.shape[0]):
        token_types = mm_token_type_ids[batch_idx]
        if attention_mask is not None:
            valid = attention_mask[batch_idx].bool()
            token_types = token_types[valid]
        pieces = []
        current_pos = 0
        for modality, start, end in _modality_spans(token_types):
            if modality == 0:
                length = end - start
                pieces.append(torch.arange(length, device=input_ids.device).view(1, -1).expand(3, -1) + current_pos)
                current_pos += length
                continue
            grid_thw = next(grid_iters[modality])
            vision_positions = _vision_token_positions(current_pos, grid_thw, spatial_merge_size, input_ids.device)
            if vision_positions.shape[-1] != end - start:
                raise ValueError(
                    f"Vision grid {tuple(int(item) for item in grid_thw)} covers {vision_positions.shape[-1]} "
                    f"tokens, but the modality span has {end - start}."
                )
            pieces.append(vision_positions)
            current_pos += max(int(grid_thw[1]), int(grid_thw[2])) // spatial_merge_size
        positions = torch.cat(pieces, dim=1)
        if attention_mask is not None:
            position_ids[:, batch_idx, attention_mask[batch_idx].bool()] = positions.to(position_ids.device)
        else:
            position_ids[:, batch_idx] = positions.to(position_ids.device)
    return position_ids


def resolve_language_position_ids(
    input_ids,
    position_ids,
    attention_mask,
    image_grid_thw,
    video_grid_thw,
    mm_token_type_ids,
    spatial_merge_size,
):
    """Keep an explicit position tensor. Image or video grids build MRoPE positions."""
    if position_ids is not None:
        return position_ids
    if image_grid_thw is None and video_grid_thw is None:
        return None
    if input_ids is None or mm_token_type_ids is None:
        raise ValueError(
            "Image or video grids require input_ids and mm_token_type_ids to build language MRoPE positions."
        )
    if spatial_merge_size is None:
        raise ValueError("Language MRoPE for vision tokens needs the vision tower spatial_merge_size.")
    return language_mrope_positions(
        input_ids,
        mm_token_type_ids,
        int(spatial_merge_size),
        image_grid_thw,
        video_grid_thw,
        attention_mask,
    )


def inject_vision_embeds(
    model,
    input_ids,
    inputs_embeds,
    pixel_values=None,
    image_grid_thw=None,
    pixel_values_videos=None,
    video_grid_thw=None,
):
    """Run the vision tower and write its outputs over image and video placeholders."""
    visual = getattr(getattr(model, "model", None), "visual", None)
    if not isinstance(visual, VisionModel) or input_ids is None:
        return inputs_embeds
    if pixel_values is None and pixel_values_videos is None:
        return inputs_embeds
    config = model.config
    image_token = getattr(config, "image_token_id", None)
    if image_token is None:
        raise ValueError("config.image_token_id is required to place vision features onto placeholder tokens.")
    if inputs_embeds is None:
        inputs_embeds = model.model.language_model.embed_tokens(input_ids)
    image_mask, video_mask = _placeholder_masks(
        input_ids,
        image_token,
        getattr(config, "video_start_token_id", -1),
        getattr(config, "video_end_token_id", -1),
    )
    if pixel_values is not None:
        inputs_embeds = _scatter_features(inputs_embeds, image_mask, visual(pixel_values, image_grid_thw))
    if pixel_values_videos is not None:
        inputs_embeds = _scatter_features(inputs_embeds, video_mask, visual(pixel_values_videos, video_grid_thw))
    return inputs_embeds


class Transformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = GlmLoopModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(
        self,
        input_ids=None,
        inputs_embeds=None,
        pixel_values=None,
        image_grid_thw=None,
        pixel_values_videos=None,
        video_grid_thw=None,
        **kwargs,
    ):
        visual = getattr(self.model, "visual", None)
        inputs_embeds = inject_vision_embeds(
            self,
            input_ids,
            inputs_embeds,
            pixel_values,
            image_grid_thw,
            pixel_values_videos,
            video_grid_thw,
        )
        return self.model.language_model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=kwargs.get("attention_mask"),
            position_ids=kwargs.get("position_ids"),
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=kwargs.get("mm_token_type_ids"),
            spatial_merge_size=None if visual is None else visual.spatial_merge_size,
        )


class PreviewPlaceholder(nn.Module):
    """Keeps a ModuleList index reserved after a shared-layer preview copy is dropped."""
