#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
Copyright (c) 2026 Huawei Technologies Co., Ltd.
msmodelslim is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch

from msmodelslim.app.train.qat.optimizer.registry import register


class RelativeAlphaAdamW(torch.optim.AdamW):
    """AdamW with log-space LSQ alpha updates and relative clamps.

    Parameters in a group tagged ``qat_group="qparam"`` keep fp32 optimizer
    state and an fp32 master copy. Updates follow:

        alpha <- alpha * exp(-lr * m_hat / (sqrt(v_hat) + eps))

    then clamped to ``[alpha_min_ratio, alpha_max_ratio] * alpha0``.
    Weight groups are updated by the stock AdamW path.
    """

    def __init__(
        self,
        params: Any,
        *args: Any,
        alpha_ref: Optional[Dict[int, torch.Tensor]] = None,
        alpha_min_ratio: float = 0.5,
        alpha_max_ratio: float = 2.0,
        **kwargs: Any,
    ):
        super().__init__(params, *args, **kwargs)
        self._alpha_min_ratio = float(alpha_min_ratio)
        self._alpha_max_ratio = float(alpha_max_ratio)
        self._alpha_ref = dict(alpha_ref or {})

    def _init_state(self, param: Any) -> Dict[str, Any]:
        state = self.state[param]
        if "exp_avg" not in state:
            state["step"] = 0
            state["exp_avg"] = torch.zeros_like(param, dtype=torch.float32)
            state["exp_avg_sq"] = torch.zeros_like(param, dtype=torch.float32)
            alpha_master = param.detach().to(torch.float32).clone()
            state["alpha_master"] = alpha_master
            # Capture the reference before the first update. FSDP2 replaces the
            # parameter object during prepare, so constructor-time id() lookups
            # must not be the only source of the clamp reference.
            state["alpha_ref"] = alpha_master.clone()
        return state

    @torch.no_grad()
    def _update_qparam(self, param: Any, grad: torch.Tensor, group: Dict[str, Any]) -> None:
        state = self._init_state(param)
        state["step"] += 1
        beta1, beta2 = group["betas"]
        eps = float(group["eps"])
        lr = float(group["lr"])
        exp_avg = state["exp_avg"]
        exp_avg_sq = state["exp_avg_sq"]
        grad_fp32 = grad.to(torch.float32)
        exp_avg.mul_(beta1).add_(grad_fp32, alpha=1.0 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)
        bias_correction1 = 1.0 - beta1 ** state["step"]
        bias_correction2 = 1.0 - beta2 ** state["step"]
        denom = exp_avg_sq.div(bias_correction2).sqrt_().add_(eps)
        direction = exp_avg.div(bias_correction1).div_(denom)
        master = state["alpha_master"]
        master.mul_(torch.exp(-lr * direction))
        min_ratio = self._alpha_min_ratio
        max_ratio = self._alpha_max_ratio
        ref = self._alpha_ref.get(id(param))
        if ref is None or ref.device != master.device or ref.shape != master.shape:
            ref = state["alpha_ref"]
        master.clamp_(min=min_ratio * ref, max=max_ratio * ref)
        param.copy_(master.to(param.dtype))

    @torch.no_grad()
    def step(self, closure: Any = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        deferred = []
        for group in self.param_groups:
            if group.get("qat_group") != "qparam":
                continue
            for param in group["params"]:
                if param.grad is None:
                    continue
                deferred.append((param, param.grad, group))
                param.grad = None

        super().step()

        for param, grad, group in deferred:
            self._update_qparam(param, grad, group)
        return loss


def _optimizer_kwargs(update_cfg: Any) -> Dict[str, Any]:
    return {
        "alpha_min_ratio": float(update_cfg.alpha_min_ratio),
        "alpha_max_ratio": float(update_cfg.alpha_max_ratio),
    }


register("log_space", RelativeAlphaAdamW, kwargs_from_config=_optimizer_kwargs)

__all__ = ["RelativeAlphaAdamW"]
