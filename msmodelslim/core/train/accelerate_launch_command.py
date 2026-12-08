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

import os
from typing import Dict, List

from msmodelslim.core.const import DeviceType
from msmodelslim.core.train.train_launch_spec import TrainLaunchSpec

WORKER_LOG_LEVEL_ENV = "MSMODELSLIM_WORKER_LOG_LEVEL"
_FSDP_STATE_DICT_TYPE = "FULL_STATE_DICT"


class AccelerateLaunchCommand:
    """Build the ``accelerate launch`` argv and child-only environment."""

    def __init__(self, spec: TrainLaunchSpec) -> None:
        self.spec = spec

    def argv(self) -> List[str]:
        spec = self.spec
        command = [
            "accelerate",
            "launch",
            "--num_processes",
            str(spec.num_processes),
            "--num_machines",
            "1",
            "--main_process_port",
            str(spec.master_port),
            "--mixed_precision",
            "no",
            "--dynamo_backend",
            "no",
        ]
        if spec.num_processes > 1:
            command.extend(
                [
                    "--use_fsdp",
                    "--fsdp_version",
                    "2",
                    "--fsdp_cpu_ram_efficient_loading",
                    "true",
                    "--fsdp_activation_checkpointing",
                    "false",
                    "--fsdp_auto_wrap_policy",
                    "TRANSFORMER_BASED_WRAP",
                    "--fsdp_offload_params",
                    "false",
                    "--fsdp_reshard_after_forward",
                    "true",
                    "--fsdp_state_dict_type",
                    _FSDP_STATE_DICT_TYPE,
                ]
            )
        command.extend(
            [
                "-m",
                spec.entry_module,
                "--config",
                str(spec.config_path),
                "--model-path",
                str(spec.model_path),
                "--model-type",
                str(spec.model_type),
                "--save-path",
                str(spec.save_path),
                "--device",
                spec.device.value,
            ]
        )
        if spec.device_indices:
            command.extend(
                [
                    "--device-indices",
                    ",".join(str(index) for index in spec.device_indices),
                ]
            )
        return command

    def env(self) -> Dict[str, str]:
        env = dict(os.environ)
        env[WORKER_LOG_LEVEL_ENV] = self.spec.log_level
        if self.spec.device != DeviceType.CPU and self.spec.device_indices:
            env["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(str(index) for index in self.spec.device_indices)
        return env


__all__ = ["AccelerateLaunchCommand", "WORKER_LOG_LEVEL_ENV"]
