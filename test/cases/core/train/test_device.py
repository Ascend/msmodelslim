#!/usr/bin/env python
# -*- coding: UTF-8 -*-

import sys
import types
from unittest.mock import MagicMock

import pytest
import torch

from msmodelslim.core.train import device


def _install_fake_npu(monkeypatch, npu):
    module = types.ModuleType("torch_npu")
    module.npu = npu
    monkeypatch.setitem(sys.modules, "torch_npu", module)


def test_accelerator_device_returns_cpu_when_no_accelerator_available(monkeypatch):
    unavailable = MagicMock()
    unavailable.is_available.return_value = False
    _install_fake_npu(monkeypatch, unavailable)
    monkeypatch.setattr(torch, "npu", None, raising=False)

    assert device.accelerator_device() == torch.device("cpu")


def test_get_device_memory_returns_npu_gib_stats_when_accelerator_available(monkeypatch):
    npu = MagicMock()
    npu.is_available.return_value = True
    npu.memory_allocated.return_value = 2 * 1024**3
    npu.memory_reserved.return_value = 3 * 1024**3
    _install_fake_npu(monkeypatch, npu)

    assert device.get_device_memory() == ("npu", 2.0, 3.0)


def test_os_local_rank_prefers_local_rank_when_both_envs_exist(monkeypatch):
    monkeypatch.setenv("LOCAL_RANK", "2")
    monkeypatch.setenv("RANK", "9")
    assert device.os_local_rank() == "2"


def test_os_local_rank_falls_back_to_rank_when_local_rank_absent(monkeypatch):
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.setenv("RANK", "4")
    assert device.os_local_rank() == "4"


def test_log_device_memory_logs_allocated_and_reserved_when_stats_available(monkeypatch):
    logger = MagicMock()
    monkeypatch.setattr(device, "get_logger", lambda: logger)
    monkeypatch.setattr(device, "get_device_memory", lambda: ("npu", 1.25, 2.5))

    device.log_device_memory("snap", rank=3)

    logger.info.assert_called_once_with(
        "memory[%s] rank=%s device=%s allocated=%.3fGiB reserved=%.3fGiB",
        "snap",
        3,
        "npu",
        1.25,
        2.5,
    )


def test_all_reduce_sum_float_returns_local_value_when_world_size_one(monkeypatch):
    fake_dist = MagicMock()
    fake_dist.is_available.return_value = True
    fake_dist.is_initialized.return_value = True
    fake_dist.get_world_size.return_value = 1
    monkeypatch.setattr(device, "dist", fake_dist)

    assert device.all_reduce_sum_float(2.5) == 2.5
    fake_dist.all_reduce.assert_not_called()


def test_all_reduce_sum_float_reduces_with_sum_when_distributed(monkeypatch):
    fake_dist = MagicMock()
    fake_dist.is_available.return_value = True
    fake_dist.is_initialized.return_value = True
    fake_dist.get_world_size.return_value = 2

    def _double(tensor, op):
        assert op == fake_dist.ReduceOp.SUM
        tensor.mul_(2)

    fake_dist.all_reduce.side_effect = _double
    monkeypatch.setattr(device, "dist", fake_dist)
    monkeypatch.setattr(device, "accelerator_device", lambda: torch.device("cpu"))

    assert device.all_reduce_sum_float(1.5) == pytest.approx(3.0)


def test_empty_device_cache_empties_accelerator_cache_when_available(monkeypatch):
    npu = MagicMock()
    npu.is_available.return_value = True
    _install_fake_npu(monkeypatch, npu)
    collect = MagicMock()
    monkeypatch.setattr(device.gc, "collect", collect)

    device.empty_device_cache()

    collect.assert_called_once_with()
    npu.empty_cache.assert_called_once_with()
