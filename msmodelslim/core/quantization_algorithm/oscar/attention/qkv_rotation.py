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

import torch

from ..common.types import (
    accumulate_scatter,
    compute_rotation_from_covariance,
)


def attention_weighted_value_covariance(
    scatter: torch.Tensor,
    count: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> torch.Tensor:
    """Attention-score weighted value covariance.

    ``key`` and ``value`` are ``[tokens, kv_heads, head_dim]``. The per-token
    weight is ``k (Q^T Q) k^T`` using the query covariance of that KV head.
    """
    key = key.double()
    value = value.double()
    kv_heads = key.shape[1]
    n_tokens = key.shape[0]
    head_dim = key.shape[-1]
    covariance = torch.zeros(head_dim, head_dim, dtype=torch.float64)
    for head in range(kv_heads):
        qtq = scatter[head] / count[head].clamp(min=1e-12)
        key_head = key[:, head, :]
        value_head = value[:, head, :]
        weights = (key_head @ qtq * key_head).sum(dim=1).clamp_min(0.0)
        weights = weights / weights.sum().clamp(min=1e-12) * n_tokens
        weighted = value_head * weights.unsqueeze(1).sqrt()
        covariance += weighted.T @ weighted / n_tokens
    covariance /= kv_heads
    return (covariance + covariance.transpose(0, 1)) / 2


def compute_value_rotation(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    composition: str = "r_h_pbr",
) -> torch.Tensor:
    """Fit a rotation from the attention-weighted value covariance."""
    scatter, count = accumulate_scatter(q, int(k.shape[1]))
    return compute_rotation_from_covariance(attention_weighted_value_covariance(scatter, count, k, v), composition)
