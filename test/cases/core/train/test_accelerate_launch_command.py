#!/usr/bin/env python
# -*- coding: UTF-8 -*-

from pathlib import Path

from msmodelslim.core.const import DeviceType
from msmodelslim.core.train.accelerate_launch_command import (
    AccelerateLaunchCommand,
    WORKER_LOG_LEVEL_ENV,
)
from msmodelslim.core.train.train_launch_spec import TrainLaunchSpec


def _spec(**overrides):
    defaults = dict(
        config_path=Path("/cfg/train.yaml"),
        model_path=Path("/model"),
        model_type="Qwen3-8B",
        save_path=Path("/out"),
        device=DeviceType.NPU,
        device_indices=None,
        master_port="29500",
        log_level="info",
    )
    defaults.update(overrides)
    return TrainLaunchSpec(**defaults)


def test_AccelerateLaunchCommand_argv_uses_single_process_without_fsdp_when_device_indices_absent():
    command = AccelerateLaunchCommand(_spec()).argv()

    assert command[:6] == ["accelerate", "launch", "--num_processes", "1", "--num_machines", "1"]
    assert "--use_fsdp" not in command
    assert command[-12:] == [
        "-m",
        "msmodelslim.core.train.rank_worker",
        "--config",
        "/cfg/train.yaml",
        "--model-path",
        "/model",
        "--model-type",
        "Qwen3-8B",
        "--save-path",
        "/out",
        "--device",
        "npu",
    ]


def test_AccelerateLaunchCommand_argv_adds_fsdp_and_indices_when_multi_process():
    command = AccelerateLaunchCommand(_spec(device_indices=[0, 2])).argv()

    assert command[command.index("--num_processes") + 1] == "2"
    assert command[command.index("--fsdp_state_dict_type") + 1] == "FULL_STATE_DICT"
    assert command[-2:] == ["--device-indices", "0,2"]


def test_AccelerateLaunchCommand_env_sets_worker_level_and_visible_devices_when_npu_multi_device(monkeypatch):
    monkeypatch.setenv("BASE_ENV", "kept")

    env = AccelerateLaunchCommand(_spec(device_indices=[1, 3])).env()

    assert env["BASE_ENV"] == "kept"
    assert env[WORKER_LOG_LEVEL_ENV] == "info"
    assert env["ASCEND_RT_VISIBLE_DEVICES"] == "1,3"


def test_AccelerateLaunchCommand_env_keeps_visible_devices_absent_when_cpu(monkeypatch):
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)

    env = AccelerateLaunchCommand(_spec(device=DeviceType.CPU, device_indices=[0, 1])).env()

    assert env[WORKER_LOG_LEVEL_ENV] == "info"
    assert "ASCEND_RT_VISIBLE_DEVICES" not in env
