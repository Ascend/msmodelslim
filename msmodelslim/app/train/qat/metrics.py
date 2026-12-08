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

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
from torch import nn

from msmodelslim.app.train.qat.optimizer.qparam_group_builder import matches_qparam
from msmodelslim.core.train.device import accelerator_device
from msmodelslim.utils.logging import get_logger


@dataclass(frozen=True)
class QParamStats:
    """qparam(α) 全规约统计量。"""

    count: int
    mean: float
    vmin: float
    vmax: float


def _local_tensor(param: Any) -> Optional[torch.Tensor]:
    tensor = param
    if hasattr(tensor, "to_local"):
        try:
            tensor = tensor.to_local()
        except Exception:  # pragma: no cover - dist backend drift
            return None
    if not isinstance(tensor, torch.Tensor) or tensor.numel() == 0:
        return None
    return tensor.detach()


def _local_qparam_accum(
    model: nn.Module,
    param_names: Tuple[str, ...],
) -> Tuple[int, float, float, float]:
    local_n = 0
    local_sum = 0.0
    local_min = float("inf")
    local_max = float("-inf")
    for name, param in model.named_parameters():
        if not matches_qparam(name, param_names):
            continue
        tensor = _local_tensor(param)
        if tensor is None:
            continue
        values = tensor.float()
        local_n += int(values.numel())
        local_sum += float(values.sum().item())
        local_min = min(local_min, float(values.min().item()))
        local_max = max(local_max, float(values.max().item()))
    return local_n, local_sum, local_min, local_max


@torch.no_grad()
def qparam_summary_distributed(
    model: nn.Module,
    param_names: Sequence[str],
) -> Optional[QParamStats]:
    """全规约 qparam 统计 (count, mean, min, max)；无命中时返回 None。"""
    local_n, local_sum, local_min, local_max = _local_qparam_accum(model, tuple(param_names))
    reduce_dtype = torch.float32
    n_sum = torch.tensor(
        [float(local_n), local_sum],
        device=accelerator_device(),
        dtype=reduce_dtype,
    )
    min_t = torch.tensor(
        local_min if local_n > 0 else 1.0e38,
        device=n_sum.device,
        dtype=reduce_dtype,
    )
    max_t = torch.tensor(
        local_max if local_n > 0 else -1.0e38,
        device=n_sum.device,
        dtype=reduce_dtype,
    )
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        try:
            dist.all_reduce(n_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(min_t, op=dist.ReduceOp.MIN)
            dist.all_reduce(max_t, op=dist.ReduceOp.MAX)
        except Exception:
            get_logger().warning(
                "QAT qparam all-reduce failed; using local-shard stats.",
                exc_info=True,
            )
            n_sum = torch.tensor([float(local_n), local_sum], dtype=reduce_dtype)
            min_t = torch.tensor(local_min if local_n > 0 else 1.0e38, dtype=reduce_dtype)
            max_t = torch.tensor(local_max if local_n > 0 else -1.0e38, dtype=reduce_dtype)

    count = int(n_sum[0].item())
    if count <= 0:
        return None
    return QParamStats(
        count=count,
        mean=float(n_sum[1].item()) / count,
        vmin=float(min_t.item()),
        vmax=float(max_t.item()),
    )


class QParamStatsCollector:
    """qparam(α) 统计收集器：eval 或每 N 步全规约刷新，其余步复用缓存。"""

    MIN_REFRESH_INTERVAL = 10

    def __init__(self, param_names: Sequence[str]):
        self._param_names = tuple(param_names)
        self._cache: Optional[QParamStats] = None
        self._cache_step: int = -1

    def summary(
        self,
        model: nn.Module,
        *,
        step: int,
        is_eval: bool,
        min_interval: int = 1,
    ) -> Optional[QParamStats]:
        interval = max(int(min_interval), self.MIN_REFRESH_INTERVAL)
        need_refresh = is_eval or self._cache is None or (step - self._cache_step) >= interval
        if need_refresh:
            self._cache = qparam_summary_distributed(model, self._param_names)
            self._cache_step = step
        return self._cache


class QATLogMetrics:
    """Attach QAT-specific learning rates and α statistics to CoreTrainer logs."""

    def __init__(self, param_names: Sequence[str]):
        self._stats = QParamStatsCollector(param_names)

    def __call__(self, trainer: Any, logs: Dict[str, Any]) -> None:
        optimizer = getattr(trainer, "optimizer", None)
        if optimizer is not None:
            for group in optimizer.param_groups:
                tag = group.get("qat_group")
                lr = group.get("lr")
                if lr is None:
                    continue
                if tag == "weight" and "lr_weight" not in logs:
                    logs["lr_weight"] = float(lr)
                elif tag == "qparam":
                    logs["lr_qparam"] = float(lr)

        model = getattr(trainer, "model", None)
        if model is None:
            return
        eval_log = any(str(key).startswith("eval_") for key in logs)
        stats = self._stats.summary(
            model,
            step=int(getattr(getattr(trainer, "state", None), "global_step", 0) or 0),
            is_eval=eval_log,
            min_interval=int(getattr(getattr(trainer, "args", None), "logging_steps", 1) or 1),
        )
        if stats is None:
            return
        logs["clip_val_n"] = float(stats.count)
        logs["clip_val_mean"] = float(stats.mean)
        logs["clip_val_min"] = float(stats.vmin)
        logs["clip_val_max"] = float(stats.vmax)


__all__ = [
    "QATLogMetrics",
    "QParamStats",
    "QParamStatsCollector",
    "qparam_summary_distributed",
]
