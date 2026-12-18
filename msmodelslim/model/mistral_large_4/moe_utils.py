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

Expert-parallel utilities for Mistral-Large-4 MoE layers.
"""

import torch
import torch.distributed as dist
from torch import nn

from msmodelslim.model.common.utils import resolve_expert_ep_range
from msmodelslim.utils.logging import get_logger

try:
    from transformers.models.mistral_large4.modeling_mistral_large4 import (
        MistralLarge4TextMLP,
        MistralLarge4TextTopkRouter,
    )
except ImportError as error:  # pragma: no cover - exercised only on old transformers
    get_logger().warning("Failed to import Mistral-Large-4 modules: %s", error)
    MistralLarge4TextMLP = None
    MistralLarge4TextTopkRouter = None


def _num_experts(config) -> int:
    value = (
        getattr(config, "num_local_experts", None)
        or getattr(config, "n_routed_experts", None)
        or getattr(config, "num_experts", None)
    )
    if not value:
        raise ValueError("Mistral-Large-4 config has no routed expert count")
    return int(value)


class UnstackedMistralLarge4TextMoE(nn.Module):
    """Mistral-Large-4 MoE with checkpoint-friendly expert paths.

    Under EP every rank keeps a full-length ``ModuleList`` so parameter names
    remain stable, but only instantiate the experts in its contiguous local
    range. Non-local slots are ``None`` and therefore become local-only modules
    in ``DistHelper``.
    """

    def __init__(self, config):
        super().__init__()
        if MistralLarge4TextTopkRouter is None or MistralLarge4TextMLP is None:
            raise ImportError("Mistral-Large-4 MoE classes are unavailable; install transformers >= 5.21")

        self.config = config
        self.num_experts = _num_experts(config)
        ep_size, ep_rank, start, end = resolve_expert_ep_range(self.num_experts)
        self.ep_size = ep_size
        self.ep_rank = ep_rank
        self.experts_start_idx = start
        self.experts_end_idx = end
        self.experts = nn.ModuleList(
            [
                MistralLarge4TextMLP(
                    config=config,
                    intermediate_size=config.moe_intermediate_size,
                )
                if start <= expert_idx < end
                else None
                for expert_idx in range(self.num_experts)
            ]
        )
        self.gate = MistralLarge4TextTopkRouter(config)
        self.shared_experts = MistralLarge4TextMLP(
            config=config,
            intermediate_size=config.moe_intermediate_size * config.n_shared_experts,
        )

        if ep_size > 1:
            get_logger().info(
                "MistralLarge4 MoE EP enabled: rank=%s/%s experts=[%s, %s) of %s",
                ep_rank,
                ep_size,
                start,
                end,
                self.num_experts,
            )

    def _local_expert_inference(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Compute only this rank's experts without materializing all experts."""
        output = torch.zeros(
            hidden_states.shape[0],
            hidden_states.shape[-1],
            dtype=torch.float32,
            device=hidden_states.device,
        )
        for expert_idx in range(self.experts_start_idx, self.experts_end_idx):
            expert = self.experts[expert_idx]
            if expert is None:
                continue
            token_idx, topk_pos = torch.where(topk_indices == expert_idx)
            if token_idx.numel() == 0:
                continue
            expert_output = expert(hidden_states[token_idx])
            output[token_idx] += expert_output.float() * topk_weights[token_idx, topk_pos].unsqueeze(-1).float()
        return output.type_as(hidden_states)

    def forward(self, hidden_states):
        if self.training:
            raise NotImplementedError("Training mode is not supported in MistralLarge4TextMoE")

        use_ep = dist.is_initialized() and dist.get_world_size() > 1
        if use_ep:
            from msmodelslim.utils.distributed import DistHelper

            seq_len_this_rank = hidden_states.size(1)
            seq_len_tensor = torch.tensor(
                [seq_len_this_rank],
                dtype=torch.long,
                device=hidden_states.device,
            )
            seq_len_list = [torch.zeros_like(seq_len_tensor) for _ in range(dist.get_world_size())]
            dist.all_gather(seq_len_list, seq_len_tensor)
            seq_lens = [int(value.item()) for value in seq_len_list]
            rank = dist.get_rank()
            start_pos = sum(seq_lens[:rank])
            end_pos = start_pos + seq_len_this_rank
            hidden_states = torch.cat(DistHelper.gather_variable_shapes(hidden_states), dim=1)
        else:
            start_pos = 0
            end_pos = hidden_states.size(1)

        residuals = hidden_states
        orig_shape = hidden_states.shape
        _, topk_weights, topk_indices = self.gate(hidden_states)
        flat_hidden_states = hidden_states.view(-1, hidden_states.shape[-1])

        final_hidden_states = self._local_expert_inference(
            flat_hidden_states,
            topk_weights,
            topk_indices,
        )
        final_hidden_states = final_hidden_states.view(*orig_shape)
        if not use_ep or dist.get_rank() == 0:
            final_hidden_states = final_hidden_states + self.shared_experts(residuals)
        if use_ep:
            dist.all_reduce(final_hidden_states)
            final_hidden_states = final_hidden_states[:, start_pos:end_pos, :]
        return final_hidden_states
