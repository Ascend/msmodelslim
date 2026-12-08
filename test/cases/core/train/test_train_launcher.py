#!/usr/bin/env python
# -*- coding: UTF-8 -*-

import inspect
import os
import socket
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from msmodelslim.core.const import DeviceType
from msmodelslim.core.train.accelerate_launch_command import WORKER_LOG_LEVEL_ENV
from msmodelslim.core.train.train_launcher import TrainLauncher
from msmodelslim.utils.exception import UnsupportedError

_ENTRY = "msmodelslim.app.train.qat.train"


def _free_port() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return str(sock.getsockname()[1])


def _install_subprocess(monkeypatch, returncode=0, side_effect=None) -> MagicMock:
    run_mock = MagicMock(side_effect=side_effect, return_value=SimpleNamespace(returncode=returncode))
    monkeypatch.setattr("msmodelslim.core.train.train_launcher.subprocess.run", run_mock)
    return run_mock


def _launch(tmp_path, *, device=DeviceType.NPU, device_indices=None):
    return TrainLauncher().launch(
        model_path=tmp_path / "model",
        model_type="Dummy",
        save_path=tmp_path / "out",
        config_path=tmp_path / "qat.yaml",
        device=device,
        device_indices=device_indices,
        entry_module=_ENTRY,
    )


def _value_after(argv, option):
    return argv[argv.index(option) + 1]


def test_TrainLauncher_launch_runs_accelerate_for_single_process(tmp_path, monkeypatch):
    run_mock = _install_subprocess(monkeypatch)
    before_env = dict(os.environ)

    _launch(tmp_path)

    run_mock.assert_called_once()
    argv = run_mock.call_args.args[0]
    env = run_mock.call_args.kwargs["env"]
    assert argv[:2] == ["accelerate", "launch"]
    assert _value_after(argv, "--num_processes") == "1"
    assert _value_after(argv, "--num_machines") == "1"
    assert int(_value_after(argv, "--main_process_port")) > 0
    assert _value_after(argv, "--mixed_precision") == "no"
    assert _value_after(argv, "--dynamo_backend") == "no"
    assert _value_after(argv, "-m") == _ENTRY
    assert _value_after(argv, "--config") == str(tmp_path / "qat.yaml")
    assert _value_after(argv, "--model-path") == str(tmp_path / "model")
    assert _value_after(argv, "--model-type") == "Dummy"
    assert _value_after(argv, "--save-path") == str(tmp_path / "out")
    assert _value_after(argv, "--device") == "npu"
    assert "--device-indices" not in argv
    assert "--use_fsdp" not in argv
    assert "--gpu_ids" not in argv
    assert WORKER_LOG_LEVEL_ENV in env
    assert "ACCELERATE_USE_FSDP" not in env
    assert "ASCEND_RT_VISIBLE_DEVICES" not in env
    assert dict(os.environ) == before_env


def test_TrainLauncher_launch_uses_fsdp_and_child_env_for_multiple_devices(tmp_path, monkeypatch):
    run_mock = _install_subprocess(monkeypatch)

    _launch(tmp_path, device_indices=[0, 1, 3])

    argv = run_mock.call_args.args[0]
    env = run_mock.call_args.kwargs["env"]
    assert _value_after(argv, "--num_processes") == "3"
    assert _value_after(argv, "--device-indices") == "0,1,3"
    assert "--use_fsdp" in argv
    assert _value_after(argv, "--fsdp_version") == "2"
    assert _value_after(argv, "--fsdp_state_dict_type") == "FULL_STATE_DICT"
    assert env["ASCEND_RT_VISIBLE_DEVICES"] == "0,1,3"
    assert "ACCELERATE_USE_FSDP" not in env
    assert "FSDP_VERSION" not in env


def test_TrainLauncher_launch_treats_empty_device_indices_as_single_process(tmp_path, monkeypatch):
    run_mock = _install_subprocess(monkeypatch)

    _launch(tmp_path, device_indices=[])

    argv = run_mock.call_args.args[0]
    assert _value_after(argv, "--num_processes") == "1"
    assert "--device-indices" not in argv
    assert "--use_fsdp" not in argv


def test_TrainLauncher_launch_does_not_set_ascend_visibility_for_cpu(tmp_path, monkeypatch):
    run_mock = _install_subprocess(monkeypatch)
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)

    _launch(tmp_path, device=DeviceType.CPU, device_indices=[0, 1])

    env = run_mock.call_args.kwargs["env"]
    assert _value_after(run_mock.call_args.args[0], "--device") == "cpu"
    assert "ASCEND_RT_VISIBLE_DEVICES" not in env


def test_TrainLauncher_launch_uses_requested_master_port_when_free(tmp_path, monkeypatch):
    run_mock = _install_subprocess(monkeypatch)
    port = _free_port()
    monkeypatch.setenv("MASTER_PORT", port)

    _launch(tmp_path)

    assert _value_after(run_mock.call_args.args[0], "--main_process_port") == port


def test_TrainLauncher_launch_raises_training_error_when_subprocess_fails(tmp_path, monkeypatch):
    _install_subprocess(monkeypatch, returncode=7)

    with pytest.raises(RuntimeError, match="code 7"):
        _launch(tmp_path)


def test_TrainLauncher_launch_raises_unsupported_when_accelerate_missing(tmp_path, monkeypatch):
    _install_subprocess(monkeypatch, side_effect=FileNotFoundError("accelerate"))

    with pytest.raises(UnsupportedError, match="accelerate executable"):
        _launch(tmp_path)


def test_TrainLauncher_launch_uses_rank_worker_when_entry_module_omitted(tmp_path, monkeypatch):
    run_mock = _install_subprocess(monkeypatch)

    TrainLauncher().launch(
        model_path=tmp_path / "model",
        model_type="Dummy",
        save_path=tmp_path / "out",
        config_path=tmp_path / "train.yaml",
    )

    argv = run_mock.call_args.args[0]
    assert _value_after(argv, "-m") == "msmodelslim.core.train.rank_worker"


@pytest.mark.parametrize("entry_module", ["", "   "])
def test_TrainLauncher_launch_uses_rank_worker_when_entry_module_blank(tmp_path, monkeypatch, entry_module):
    run_mock = _install_subprocess(monkeypatch)

    TrainLauncher().launch(
        model_path=tmp_path / "model",
        model_type="Dummy",
        save_path=tmp_path / "out",
        config_path=tmp_path / "train.yaml",
        entry_module=entry_module,
    )

    argv = run_mock.call_args.args[0]
    assert _value_after(argv, "-m") == "msmodelslim.core.train.rank_worker"


def test_TrainLauncher_does_not_import_qat_task_layer():
    import msmodelslim.core.train.accelerate_launch_command as command_module
    import msmodelslim.core.train.train_launcher as launcher_module

    assert "msmodelslim.app.train.qat" not in inspect.getsource(launcher_module)
    assert "msmodelslim.app.train.qat" not in inspect.getsource(command_module)
