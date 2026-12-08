#!/usr/bin/env python
# -*- coding: UTF-8 -*-
# pylint: disable=unnecessary-lambda

import sys
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed as dist

from msmodelslim.core.const import DeviceType
from msmodelslim.core.train import worker
from msmodelslim.utils.exception import SchemaValidateError, UnsupportedError


def _worker_argv(*extra):
    return [
        "--config",
        "/cfg.yaml",
        "--model-path",
        "/model",
        "--model-type",
        "Qwen3-8B",
        "--save-path",
        "/out",
        "--device",
        "cpu",
        *extra,
    ]


def test_parse_worker_args_parses_device_indices_when_comma_separated():
    args = worker.parse_worker_args(_worker_argv("--device-indices", "0, 3"))

    assert args.device is DeviceType.CPU
    assert args.device_indices == [0, 3]


def test_parse_worker_args_rejects_empty_device_indices_when_given(capsys):
    with pytest.raises(SystemExit):
        worker.parse_worker_args(_worker_argv("--device-indices", ","))

    assert "device index list must not be empty" in capsys.readouterr().err


def test_configure_worker_logging_sets_level_when_env_present(monkeypatch):
    set_level = MagicMock()
    monkeypatch.setenv(worker.WORKER_LOG_LEVEL_ENV, "debug")
    monkeypatch.setattr(worker, "set_logger_level", set_level)

    worker.configure_worker_logging()

    set_level.assert_called_once_with("debug")


def test_initialize_process_group_returns_cpu_info_when_single_process(monkeypatch):
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)

    info = worker.initialize_process_group(DeviceType.CPU)

    assert info == {
        "local_rank": 0,
        "process_index": 0,
        "world_size": 1,
        "device": "cpu",
        "dist_initialized": bool(dist.is_available() and dist.is_initialized()),
    }


def test_initialize_process_group_rejects_invalid_rank_env_when_not_integer(monkeypatch):
    monkeypatch.setenv("LOCAL_RANK", "bad")

    with pytest.raises(SchemaValidateError, match="Invalid distributed env"):
        worker.initialize_process_group(DeviceType.CPU)


def test_initialize_process_group_initializes_group_when_multi_process(monkeypatch):
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("WORLD_SIZE", "4")

    class _DistStub:
        def __init__(self):
            self.calls = []
            self.initialized = False

        def is_initialized(self):
            return self.initialized

        def init_process_group(self, **kwargs):
            self.calls.append(kwargs)
            self.initialized = True

    stub = _DistStub()
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", stub.is_initialized)
    monkeypatch.setattr(dist, "init_process_group", stub.init_process_group)
    monkeypatch.setattr(worker, "get_logger", lambda: MagicMock())

    info = worker.initialize_process_group(DeviceType.CPU)

    assert stub.calls == [{"backend": "gloo", "init_method": "env://", "world_size": 4, "rank": 3}]
    assert info["process_index"] == 3
    assert info["world_size"] == 4
    assert info["dist_initialized"] is True


def test_initialize_process_group_wraps_failure_when_init_process_group_raises(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(dist, "init_process_group", MagicMock(side_effect=RuntimeError("boom")))

    with pytest.raises(UnsupportedError, match="Failed to initialize process group"):
        worker.initialize_process_group(DeviceType.CPU)


def test_initialize_process_group_raises_when_multi_process_stays_uninitialized(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(dist, "init_process_group", lambda **kwargs: None)

    with pytest.raises(UnsupportedError, match="Process group was not initialized"):
        worker.initialize_process_group(DeviceType.CPU)


def test_initialize_process_group_requires_torch_npu_when_npu_selected(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_npu", None)

    with pytest.raises(UnsupportedError, match="torch_npu is required"):
        worker.initialize_process_group(DeviceType.NPU)


@pytest.mark.skipif(not hasattr(torch, "npu"), reason="torch_npu is not installed")
def test_initialize_process_group_wraps_set_device_failure_when_npu_selected(monkeypatch):
    monkeypatch.setattr(torch.npu, "set_device", MagicMock(side_effect=RuntimeError("bad device")))

    with pytest.raises(UnsupportedError, match="Failed to select NPU device"):
        worker.initialize_process_group(DeviceType.NPU)
