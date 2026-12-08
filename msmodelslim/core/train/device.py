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

import gc
import os
from typing import Any, Optional, Tuple

import torch
import torch.distributed as dist

from msmodelslim.utils.logging import get_logger


def _npu_module() -> Optional[Any]:
    """Return the NPU namespace (``torch_npu.npu`` / ``torch.npu``), if available."""
    try:
        import torch_npu

        if torch_npu.npu.is_available():
            return torch_npu.npu
    except Exception:
        get_logger().debug("torch_npu is unavailable")
    npu = getattr(torch, "npu", None)
    if npu is not None and npu.is_available():
        return npu
    return None


def accelerator_device() -> torch.device:
    """Return the current accelerator device, falling back to CPU."""
    npu = _npu_module()
    if npu is None:
        return torch.device("cpu")
    current = getattr(npu, "current_device", lambda: 0)()
    return torch.device("npu", int(current))


def get_device_memory() -> Tuple[str, Optional[float], Optional[float]]:
    """Return ``(device_name, allocated_GiB, reserved_GiB)``."""
    npu = _npu_module()
    if npu is None:
        return "cpu", None, None
    return (
        "npu",
        npu.memory_allocated() / 1024.0**3,
        npu.memory_reserved() / 1024.0**3,
    )


def os_local_rank() -> str:
    """Read the local rank from the environment (``LOCAL_RANK`` then ``RANK``)."""
    return os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))


def log_device_memory(tag: str, rank: Optional[int] = None) -> None:
    """Log an accelerator memory snapshot."""
    device_name, allocated_gb, reserved_gb = get_device_memory()
    rank_s = rank if rank is not None else os_local_rank()
    if allocated_gb is None:
        get_logger().info("memory[%s] rank=%s device=cpu (no accelerator stats)", tag, rank_s)
        return
    get_logger().info(
        "memory[%s] rank=%s device=%s allocated=%.3fGiB reserved=%.3fGiB",
        tag,
        rank_s,
        device_name,
        allocated_gb,
        reserved_gb,
    )


def all_reduce_sum_float(value: float) -> float:
    """All-reduce a float32 SUM; return the value unchanged without distributed."""
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return float(value)
    tensor = torch.tensor([float(value)], device=accelerator_device(), dtype=torch.float32)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return float(tensor.item())


def empty_device_cache() -> None:
    """Release Python objects and empty the accelerator cache."""
    gc.collect()
    npu = _npu_module()
    if npu is not None:
        npu.empty_cache()


__all__ = [
    "accelerator_device",
    "all_reduce_sum_float",
    "empty_device_cache",
    "get_device_memory",
    "log_device_memory",
    "os_local_rank",
]
