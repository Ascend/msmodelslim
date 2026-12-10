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

import gc
from typing import Optional, Tuple

import torch
import torch.distributed as dist
from torch import nn
import torch.nn.functional as F

from msmodelslim.model.common.utils import resolve_expert_ep_range
from msmodelslim.pytorch.llm_ptq.accelerate_adapter.hook_adapter import (  # pylint: disable=no-name-in-module
    PrepareWeight,
)
from msmodelslim.utils.exception import SchemaValidateError
from msmodelslim.utils.logging import get_logger

__all__ = [
    "UnstackedM3MoeExpert",
    "UnstackedM3MoeBlock",
]


class UnstackedM3MoeExpert(nn.Module):
    """A single MoE expert with standard nn.Linear layers (post-conversion).

    Matches the forward semantics of the saved Mixtral-style w1/w2/w3
    expert and the transformers MiniMaxM3VLExperts slice, but exposes
    gate_proj / up_proj / down_proj so the standard quant hooks apply.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        swiglu_alpha: float = 1.702,
        swiglu_limit: float = 7.0,
        dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.swiglu_alpha = swiglu_alpha
        self.swiglu_limit = swiglu_limit

        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(x).clamp(max=self.swiglu_limit)
        up = self.up_proj(x).clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        return self.down_proj((up + 1.0) * gate * torch.sigmoid(gate * self.swiglu_alpha))


class UnstackedM3DenseMLP(nn.Module):
    """Unstacked dense MLP with separate gate_proj / up_proj (instead of fused gate_up_proj).

    Matches the forward semantics of `MiniMaxM3VLDenseMLP` but exposes
    individual nn.Linear modules so the standard quant hooks apply.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        swiglu_alpha: float = 1.702,
        swiglu_limit: float = 7.0,
        dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()
        self.swiglu_alpha = swiglu_alpha
        self.swiglu_limit = swiglu_limit
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False, dtype=dtype)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(hidden_states).clamp(max=self.swiglu_limit)
        up = self.up_proj(hidden_states).clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        glu = gate * torch.sigmoid(gate * self.swiglu_alpha)
        return self.down_proj((up + 1.0) * glu)


class UnstackedM3MoeBlock(nn.Module):
    """MiniMax-M3 MoE block with per-expert nn.Linear (post-conversion).

    Replaces a transformers `MiniMaxM3VLSparseMoeBlock` (which holds 3D
    expert weights as Parameters) by a ModuleList of standard nn.Linear
    experts, so the standard quantization pipeline can hook them.

    The router (`gate`, an `nn.Linear`) and the shared experts
    (`shared_experts`, an `UnstackedM3DenseMLP`) are also unstacked.

    When expert parallelism (EP) is active (``world_size > 1``), only experts
    in the local contiguous range ``[start, end)`` are materialized; the other
    slots of the full-length ``ModuleList`` stay ``None`` so that per-rank
    memory scales with ``1 / world_size``. Single-process runs automatically
    fall back to the full expert range.
    """

    def __init__(
        self,
        config,
        original_moe_block: Optional[nn.Module] = None,
        copy_weights: bool = False,
        expert_range: Optional[Tuple[int, int]] = None,
        dtype: Optional[torch.dtype] = None,
        layer_idx: Optional[int] = None,
    ):
        super().__init__()
        if hasattr(config, "text_config"):
            text_config = config.text_config
        else:
            text_config = config

        self.hidden_size = text_config.hidden_size
        self.intermediate_size = text_config.intermediate_size
        self.shared_intermediate_size = getattr(text_config, "shared_intermediate_size", self.intermediate_size)
        self.num_experts = text_config.num_local_experts
        self.top_k = text_config.num_experts_per_tok
        self.swiglu_alpha = getattr(text_config, "swiglu_alpha", 1.702)
        self.swiglu_limit = getattr(text_config, "swiglu_limit", 7.0)
        self.routed_scaling_factor = getattr(text_config, "routed_scaling_factor", 1.0)

        # Expert Parallelism: local contiguous expert range for this rank.
        if expert_range is None:
            ep_size, ep_rank, experts_start, experts_end = resolve_expert_ep_range(self.num_experts)
        else:
            experts_start, experts_end = int(expert_range[0]), int(expert_range[1])
            if not 0 <= experts_start <= experts_end <= self.num_experts:
                raise SchemaValidateError(
                    f"Invalid local expert range [{experts_start}, {experts_end}) for {self.num_experts} experts."
                )
            if dist.is_initialized():
                ep_size, ep_rank = dist.get_world_size(), dist.get_rank()
            else:
                ep_size, ep_rank = 1, 0
        self.ep_size = ep_size
        self.ep_rank = ep_rank
        self.experts_start_idx = experts_start
        self.experts_end_idx = experts_end

        if dtype is None and original_moe_block is not None:
            dtype = next(original_moe_block.parameters()).dtype

        self.gate = nn.Linear(self.hidden_size, self.num_experts, bias=False, dtype=dtype)
        self.experts = nn.ModuleList(
            [
                UnstackedM3MoeExpert(
                    self.hidden_size,
                    self.intermediate_size,
                    self.swiglu_alpha,
                    self.swiglu_limit,
                    dtype=dtype,
                )
                if experts_start <= i < experts_end
                else None
                for i in range(self.num_experts)
            ]
        )
        self.shared_experts = UnstackedM3DenseMLP(
            self.hidden_size,
            self.shared_intermediate_size,
            self.swiglu_alpha,
            self.swiglu_limit,
            dtype=dtype,
        )
        self.register_buffer("e_score_correction_bias", torch.zeros(self.num_experts))

        self._log_ep_check(layer_idx)

        if original_moe_block is not None and copy_weights:
            self._transform_weights_from_original(original_moe_block, in_place=False)

    def _log_ep_check(self, layer_idx: Optional[int]) -> None:
        if self.ep_size <= 1:
            return
        rank = dist.get_rank() if dist.is_initialized() else self.ep_rank
        get_logger().info(
            "[EP_CHECK] rank=%s ep_rank=%s ep_size=%s layer=%s total_experts=%s local_experts=%s "
            "expert_range=[%s,%s) non_local_experts=%s",
            rank,
            self.ep_rank,
            self.ep_size,
            layer_idx,
            self.num_experts,
            self.experts_end_idx - self.experts_start_idx,
            self.experts_start_idx,
            self.experts_end_idx,
            self.num_experts - (self.experts_end_idx - self.experts_start_idx),
        )

    def get_expert_range(self) -> Tuple[int, int]:
        """Return the local expert half-open range ``(start, end)`` for this rank."""
        return self.experts_start_idx, self.experts_end_idx

    def _infer_routed_experts(
        self,
        flat: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        expert_start: int,
        expert_end: int,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Sum the contributions of experts in ``[expert_start, expert_end)``."""
        output = torch.zeros(flat.shape[0], flat.shape[-1], dtype=out_dtype, device=flat.device)
        for expert_idx in range(expert_start, expert_end):
            expert = self.experts[expert_idx]
            if expert is None:
                continue
            token_idx, slot_idx = torch.where(top_k_index == expert_idx)
            if token_idx.numel() == 0:
                continue
            expert_out = expert(flat[token_idx]).to(out_dtype)
            output[token_idx] += expert_out * top_k_weights[token_idx, slot_idx].to(out_dtype).unsqueeze(-1)
        return output

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, hidden_dim = hidden_states.shape

        local_flat = hidden_states.reshape(-1, hidden_dim)
        # Shared experts have no cross-token interaction: compute them on this
        # rank's own tokens only, even under EP.
        shared_output = self.shared_experts(local_flat)

        use_dp_ep = self.ep_size > 1 and dist.is_initialized() and dist.get_world_size() > 1
        if use_dp_ep:
            from msmodelslim.utils.distributed import DistHelper

            # MoE is token-wise, so flatten batch into the token axis and let
            # all ranks agree on one contiguous token layout.
            local_tokens = hidden_states.reshape(1, -1, hidden_dim)
            num_local_tokens = local_tokens.shape[1]
            token_count = torch.tensor([num_local_tokens], dtype=torch.long, device=hidden_states.device)
            token_count_list = [torch.zeros_like(token_count) for _ in range(dist.get_world_size())]
            dist.all_gather(token_count_list, token_count)
            token_counts = [int(c.item()) for c in token_count_list]
            rank = dist.get_rank()
            start_pos = sum(token_counts[:rank])
            end_pos = start_pos + num_local_tokens

            # Gather every rank's tokens so that routing (top-k) is identical
            # on all ranks; each rank then only runs its local experts.
            flat = torch.cat(DistHelper.gather_variable_shapes(local_tokens), dim=1).reshape(-1, hidden_dim)
            # Accumulate in fp32 across experts and ranks for numerical stability.
            out_dtype = torch.float32
            expert_start, expert_end = self.experts_start_idx, self.experts_end_idx
        else:
            flat = local_flat
            out_dtype = flat.dtype
            expert_start, expert_end = 0, self.num_experts

        router_logits = F.linear(flat.to(self.gate.weight.dtype), self.gate.weight)
        scores = torch.sigmoid(router_logits.float())
        choice_scores = scores + self.e_score_correction_bias.unsqueeze(0)
        _, top_k_index = torch.topk(choice_scores, self.top_k, dim=-1, sorted=False)
        top_k_weights = scores.gather(1, top_k_index)
        top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)

        output = self._infer_routed_experts(flat, top_k_index, top_k_weights, expert_start, expert_end, out_dtype)

        if use_dp_ep:
            dist.all_reduce(output)
            output = output.to(flat.dtype)
            output = output.view(1, -1, hidden_dim)[:, start_pos:end_pos, :].reshape(-1, hidden_dim)

        output = output * self.routed_scaling_factor
        output = output + shared_output
        output = output.reshape(batch_size, sequence_length, hidden_dim)
        return output

    def _transform_weights_from_original(
        self,
        original_moe_block: nn.Module,
        in_place: bool = True,
    ) -> None:
        """Convert 3D expert weights (transformers native) to per-expert nn.Linear.

        The original block is assumed to be a transformers
        `MiniMaxM3VLSparseMoeBlock` with `gate` (a `MiniMaxM3VLTopKRouter`),
        `experts` (a `MiniMaxM3VLExperts`), `shared_experts`, and
        `routed_scaling_factor`.
        """
        with torch.no_grad():
            with PrepareWeight(original_moe_block.gate):
                gate_weight = original_moe_block.gate.weight.data
                self.gate.weight = nn.Parameter(gate_weight.contiguous().cpu(), requires_grad=False)
                if (
                    hasattr(original_moe_block.gate, "e_score_correction_bias")
                    and original_moe_block.gate.e_score_correction_bias is not None
                ):
                    self.e_score_correction_bias = (
                        original_moe_block.gate.e_score_correction_bias.data.cpu().contiguous()
                    )

            with PrepareWeight(original_moe_block.experts):
                full_gate_up = original_moe_block.experts.gate_up_proj.data.cpu()
                full_down = original_moe_block.experts.down_proj.data.cpu()

            inter = self.intermediate_size
            for i in range(self.num_experts):
                gate_up_i = full_gate_up[i]
                down_i = full_down[i]
                self.experts[i].gate_proj.weight = nn.Parameter(gate_up_i[:inter, :].contiguous(), requires_grad=False)
                self.experts[i].up_proj.weight = nn.Parameter(gate_up_i[inter:, :].contiguous(), requires_grad=False)
                self.experts[i].down_proj.weight = nn.Parameter(down_i.contiguous(), requires_grad=False)

            if original_moe_block.shared_experts is not None:
                with PrepareWeight(original_moe_block.shared_experts):
                    shared_gate_up = original_moe_block.shared_experts.gate_up_proj.weight.data.cpu()
                    shared_down = original_moe_block.shared_experts.down_proj.weight.data.cpu()

                shared_inter = self.shared_intermediate_size
                self.shared_experts.gate_proj.weight = nn.Parameter(
                    shared_gate_up[:shared_inter, :].contiguous(), requires_grad=False
                )
                self.shared_experts.up_proj.weight = nn.Parameter(
                    shared_gate_up[shared_inter:, :].contiguous(), requires_grad=False
                )
                self.shared_experts.down_proj.weight = nn.Parameter(shared_down.contiguous(), requires_grad=False)

            self.routed_scaling_factor = original_moe_block.routed_scaling_factor

        if in_place:
            del original_moe_block
            gc.collect()
