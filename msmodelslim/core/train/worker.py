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

import argparse
import os
from typing import Any, Dict, List, Optional, Sequence

from msmodelslim.core.const import DeviceType
from msmodelslim.core.train.accelerate_launch_command import WORKER_LOG_LEVEL_ENV
from msmodelslim.utils.exception import SchemaValidateError, UnsupportedError
from msmodelslim.utils.logging import get_logger, set_logger_level


def _parse_device_indices(value: str) -> List[int]:
    try:
        indices = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid device index list: {value!r}") from exc
    if not indices:
        raise argparse.ArgumentTypeError("device index list must not be empty")
    return indices


def parse_worker_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse arguments injected by ``TrainLauncher`` into every rank process."""
    parser = argparse.ArgumentParser(description="Run one train rank under accelerate launch.")
    parser.add_argument("--config", required=True, help="Path to the user train YAML.")
    parser.add_argument("--model-path", required=True, help="Original model directory.")
    parser.add_argument("--model-type", required=True, help="Model adapter type.")
    parser.add_argument("--save-path", required=True, help="Training output directory.")
    parser.add_argument("--device", required=True, type=DeviceType, choices=list(DeviceType))
    parser.add_argument(
        "--device-indices",
        type=_parse_device_indices,
        default=None,
        help="Comma-separated device indices, e.g. 0,1.",
    )
    return parser.parse_args(argv)


def configure_worker_logging() -> None:
    """Apply the log level selected by the parent process to this rank."""
    level = os.environ.get(WORKER_LOG_LEVEL_ENV)
    if level:
        set_logger_level(level)


def _read_rank_env() -> tuple[int, int, int]:
    local_rank = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
    rank = os.environ.get("RANK", local_rank)
    world_size = os.environ.get("WORLD_SIZE", "1")
    try:
        return int(local_rank), int(rank), int(world_size)
    except (TypeError, ValueError) as exc:
        raise SchemaValidateError(
            f"Invalid distributed env LOCAL_RANK={local_rank!r} RANK={rank!r} WORLD_SIZE={world_size!r}",
            action="Please launch training via `msmodelslim train` so accelerate launch sets the rank env.",
        ) from exc


def initialize_process_group(device: DeviceType) -> Dict[str, Any]:
    """Select this rank's device and initialize the process group when needed."""
    import torch
    import torch.distributed as dist

    local_rank, rank, world_size = _read_rank_env()
    backend = "gloo"
    runtime_device = torch.device("cpu")

    if device == DeviceType.NPU:
        try:
            import torch_npu  # noqa: F401  # pylint: disable=unused-import
        except ImportError as exc:
            raise UnsupportedError(
                "torch_npu is required to initialize an NPU training process group",
                action="Please install torch_npu before running training on NPU.",
            ) from exc
        try:
            torch.npu.set_device(local_rank)
        except Exception as exc:
            raise UnsupportedError(
                f"Failed to select NPU device local_rank={local_rank}",
                action="Please check ASCEND_RT_VISIBLE_DEVICES and the device_id configuration.",
            ) from exc
        backend = "hccl"
        runtime_device = torch.device("npu", local_rank)

    initialized = bool(dist.is_available() and dist.is_initialized())
    if world_size > 1 and not initialized:
        try:
            dist.init_process_group(
                backend=backend,
                init_method="env://",
                world_size=world_size,
                rank=rank,
            )
        except Exception as exc:
            raise UnsupportedError(
                f"Failed to initialize process group (backend={backend}, rank={rank}, world_size={world_size})",
                action="Please launch through accelerate launch and check MASTER_ADDR / MASTER_PORT.",
            ) from exc

    dist_info = {
        "local_rank": local_rank,
        "process_index": rank,
        "world_size": world_size,
        "device": str(runtime_device),
        "dist_initialized": bool(dist.is_available() and dist.is_initialized()),
    }
    if world_size > 1 and not dist_info["dist_initialized"]:
        raise UnsupportedError(
            f"Process group was not initialized (world_size={world_size})",
            action="Please launch training via `msmodelslim train` so accelerate initializes the process group.",
        )
    get_logger().info(
        "Process group ready: local_rank=%s process_index=%s world_size=%s device=%s",
        dist_info["local_rank"],
        dist_info["process_index"],
        dist_info["world_size"],
        dist_info["device"],
    )
    return dist_info


__all__ = [
    "WORKER_LOG_LEVEL_ENV",
    "configure_worker_logging",
    "initialize_process_group",
    "parse_worker_args",
]
