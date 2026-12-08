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

import logging
import os
import socket
import subprocess  # nosec B404
from pathlib import Path
from typing import List, Optional

from msmodelslim.core.const import DeviceType
from msmodelslim.core.train.accelerate_launch_command import AccelerateLaunchCommand
from msmodelslim.core.train.train_launch_spec import TrainLaunchSpec
from msmodelslim.utils.config import msmodelslim_config
from msmodelslim.utils.exception import UnsupportedError
from msmodelslim.utils.logging import get_logger, get_root_logger

_KNOWN_LOG_LEVELS = frozenset({"debug", "info", "warning", "error", "critical"})
_DEFAULT_ENTRY_MODULE = "msmodelslim.core.train.rank_worker"


class TrainLauncher:
    """Parent-process launcher: assemble a spec, execute ``accelerate launch``, translate exit code."""

    def launch(
        self,
        model_path: Path,
        model_type: str,
        save_path: Path,
        config_path: Path,
        device: DeviceType = DeviceType.NPU,
        device_indices: Optional[List[int]] = None,
        entry_module: Optional[str] = None,
    ) -> None:
        resolved_entry = self._resolve_entry_module(entry_module)
        spec = TrainLaunchSpec(
            config_path=Path(config_path),
            model_path=Path(model_path),
            model_type=str(model_type),
            save_path=Path(save_path),
            device=device,
            device_indices=list(device_indices) if device_indices is not None else None,
            master_port=self._pick_master_port(),
            log_level=self._current_log_level_name(),
            entry_module=resolved_entry,
        )
        command = AccelerateLaunchCommand(spec)
        argv = command.argv()
        env = command.env()

        get_logger().info(
            "TrainLauncher: launching accelerate: num_processes=%s device=%s entry_module=%s config=%s save_path=%s",
            spec.num_processes,
            device.value,
            spec.entry_module,
            config_path,
            save_path,
        )
        try:
            completed = subprocess.run(argv, env=env, check=False)  # nosec B603
        except FileNotFoundError as exc:
            raise UnsupportedError(
                "accelerate executable was not found",
                action="Please install accelerate before running msmodelslim train.",
            ) from exc

        if completed.returncode != 0:
            raise RuntimeError(f"Training failed: accelerate launch exited with code {completed.returncode}")

        get_logger().info(
            "TrainLauncher: all workers finished: num_processes=%s device=%s save_path=%s",
            spec.num_processes,
            device.value,
            save_path,
        )

    @staticmethod
    def _resolve_entry_module(entry_module: Optional[str]) -> str:
        """Use the caller module when it is non-empty; otherwise the generic rank worker."""
        if entry_module is not None and str(entry_module).strip():
            return str(entry_module).strip()
        return _DEFAULT_ENTRY_MODULE

    @staticmethod
    def _current_log_level_name() -> str:
        level_name = logging.getLevelName(get_root_logger().getEffectiveLevel())
        if isinstance(level_name, str) and level_name.lower() in _KNOWN_LOG_LEVELS:
            return level_name.lower()
        return msmodelslim_config.env_vars.log_level

    @staticmethod
    def _pick_master_port() -> str:
        requested = (os.environ.get("MASTER_PORT") or "").strip()
        if requested:
            if TrainLauncher._port_is_free(requested):
                return requested
            get_logger().warning(
                "MASTER_PORT=%s is already in use or invalid; picking a free port instead.",
                requested,
            )
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", 0))
            return str(sock.getsockname()[1])

    @staticmethod
    def _port_is_free(port: str) -> bool:
        try:
            port_i = int(port)
        except (TypeError, ValueError):
            return False
        if port_i < 1 or port_i > 65535:
            return False
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port_i))
            except OSError:
                return False
        return True


__all__ = ["TrainLauncher"]
