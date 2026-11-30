#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""capacity_monitor 单元测试。"""

import logging

import pytest
import torch

from msmodelslim.core.context.adaptive_context.capacity_monitor import (
    CapacityMonitor,
    DEVICE_TIER,
    MEMORY_TIER,
    DISK_TIER,
)
from msmodelslim.core.context.adaptive_context.storage_tier import (
    DeviceStorage,
    MemoryStorage,
    DiskStorage,
)
from msmodelslim.utils.exception import ContextCapacityError
from msmodelslim.infra.file_keyed_persistence import FileKeyedPersistence


def _make_tiers(device_cap, memory_cap, disk_cap, tmp_disk_dir):
    return {
        DEVICE_TIER: DeviceStorage(capacity_limit=device_cap, device="cpu"),
        MEMORY_TIER: MemoryStorage(capacity_limit=memory_cap),
        DISK_TIER: DiskStorage(capacity_limit=disk_cap, persistence=FileKeyedPersistence(root_dir=tmp_disk_dir)),
    }


class TestSelectTier:
    def test_select_tier_returns_device_when_small_tensor(self, tmp_disk_dir):
        """场景：device 容量充足。预期：张量放 device。"""
        tiers = _make_tiers(10 * 1024 * 1024, 10 * 1024 * 1024, 10 * 1024 * 1024, tmp_disk_dir)
        monitor = CapacityMonitor(tiers)
        t = torch.randn(10, 10, dtype=torch.float32)
        assert monitor.select_tier(t, t.nbytes) == DEVICE_TIER

    def test_select_tier_returns_memory_when_device_full(self, tmp_disk_dir):
        """场景：device 不足、memory 充足。预期：张量放 memory。"""
        tiers = _make_tiers(0, 10 * 1024 * 1024, 10 * 1024 * 1024, tmp_disk_dir)
        monitor = CapacityMonitor(tiers)
        t = torch.randn(10, 10, dtype=torch.float32)
        assert monitor.select_tier(t, t.nbytes) == MEMORY_TIER

    def test_select_tier_returns_disk_when_memory_full(self, tmp_disk_dir):
        """场景：device、memory 不足、disk 充足。预期：张量放 disk。"""
        tiers = _make_tiers(0, 0, 10 * 1024 * 1024, tmp_disk_dir)
        monitor = CapacityMonitor(tiers)
        t = torch.randn(10, 10, dtype=torch.float32)
        assert monitor.select_tier(t, t.nbytes) == DISK_TIER

    def test_select_tier_skips_device_when_non_tensor(self, tmp_disk_dir):
        """场景：非张量。预期：跳过 device，放 memory。"""
        tiers = _make_tiers(10 * 1024 * 1024, 10 * 1024 * 1024, 10 * 1024 * 1024, tmp_disk_dir)
        monitor = CapacityMonitor(tiers)
        assert monitor.select_tier({"a": 1}, 64) == MEMORY_TIER

    def test_select_tier_returns_disk_when_non_tensor_and_memory_full(self, tmp_disk_dir):
        """场景：非张量、memory 不足。预期：放 disk。"""
        tiers = _make_tiers(10 * 1024 * 1024, 0, 10 * 1024 * 1024, tmp_disk_dir)
        monitor = CapacityMonitor(tiers)
        assert monitor.select_tier({"a": 1}, 64) == DISK_TIER

    def test_select_tier_raises_capacity_error_when_all_tiers_exhausted(self, tmp_disk_dir):
        """场景：三级均不足。预期：抛 ContextCapacityError。"""
        tiers = _make_tiers(0, 0, 0, tmp_disk_dir)
        monitor = CapacityMonitor(tiers)
        with pytest.raises(ContextCapacityError) as exc:
            monitor.select_tier(torch.randn(10, 10), 9999)
        assert exc.value.code == 205

    def test_select_tier_prefers_disk_when_write_low_first(self, tmp_disk_dir):
        """场景：debug write_low_first=True。预期：张量优先放 disk。"""
        tiers = _make_tiers(10 * 1024 * 1024, 10 * 1024 * 1024, 10 * 1024 * 1024, tmp_disk_dir)
        monitor = CapacityMonitor(tiers)
        t = torch.randn(10, 10, dtype=torch.float32)
        tier = monitor.select_tier_with_policy(t, t.nbytes, write_low_first=True)
        assert tier == DISK_TIER


class TestNotifySpill:
    def test_select_tier_warns_once_when_device_spilled(self, tmp_disk_dir, caplog):
        """场景：device→memory 下放。预期：首次告警、二次不告警。"""
        tiers = _make_tiers(0, 10 * 1024 * 1024, 10 * 1024 * 1024, tmp_disk_dir)
        monitor = CapacityMonitor(tiers)
        # msmodelslim logger propagate=False，caplog 默认挂载在 root，需直接挂载到目标 logger
        target_logger = logging.getLogger("msmodelslim")
        target_logger.addHandler(caplog.handler)
        old_propagate = target_logger.propagate
        target_logger.propagate = False
        try:
            with caplog.at_level(logging.WARNING, logger="msmodelslim"):
                monitor.notify_spill(DEVICE_TIER)
                monitor.notify_spill(DEVICE_TIER)
            msgs = [r.message for r in caplog.records]
            spill_msgs = [m for m in msgs if "spilling to host memory" in m]
            assert len(spill_msgs) == 1
        finally:
            target_logger.removeHandler(caplog.handler)
            target_logger.propagate = old_propagate

    def test_select_tier_warns_once_when_memory_spilled(self, tmp_disk_dir, caplog):
        """场景：memory→disk 下放。预期：首次告警、二次不告警。"""
        tiers = _make_tiers(0, 0, 10 * 1024 * 1024, tmp_disk_dir)
        monitor = CapacityMonitor(tiers)
        target_logger = logging.getLogger("msmodelslim")
        target_logger.addHandler(caplog.handler)
        old_propagate = target_logger.propagate
        target_logger.propagate = False
        try:
            with caplog.at_level(logging.WARNING, logger="msmodelslim"):
                monitor.notify_spill(MEMORY_TIER)
                monitor.notify_spill(MEMORY_TIER)
            msgs = [r.message for r in caplog.records]
            spill_msgs = [m for m in msgs if "spilling to disk" in m]
            assert len(spill_msgs) == 1
        finally:
            target_logger.removeHandler(caplog.handler)
            target_logger.propagate = old_propagate


class TestBestAvailableTier:
    def test_best_available_tier_returns_device_when_tensor_and_room(self, tmp_disk_dir):
        """场景：三级均充足。预期：张量 best=device。"""
        tiers = _make_tiers(10 * 1024 * 1024, 10 * 1024 * 1024, 10 * 1024 * 1024, tmp_disk_dir)
        monitor = CapacityMonitor(tiers)
        assert monitor.best_available_tier(True, 1024) == DEVICE_TIER

    def test_best_available_tier_skips_device_when_non_tensor(self, tmp_disk_dir):
        """场景：非张量。预期：best=memory（跳过 device）。"""
        tiers = _make_tiers(10 * 1024 * 1024, 10 * 1024 * 1024, 10 * 1024 * 1024, tmp_disk_dir)
        monitor = CapacityMonitor(tiers)
        assert monitor.best_available_tier(False, 1024) == MEMORY_TIER

    def test_best_available_tier_returns_none_when_all_exhausted(self, tmp_disk_dir):
        """场景：三级均不足。预期：best 返回空串。"""
        tiers = _make_tiers(0, 0, 0, tmp_disk_dir)
        monitor = CapacityMonitor(tiers)
        assert monitor.best_available_tier(True, 99999) == ""
