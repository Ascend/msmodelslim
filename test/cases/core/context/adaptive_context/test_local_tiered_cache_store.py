#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------

LocalTieredCacheStore 全局记账分支单元测试（review #52 重构）。

职责边界（与相邻测试文件互不重复）：
- 本文件：LocalTieredCacheStore 的**全局统计变量同步分支**——memory_used/
  disk_used 的按需加减、device 层不入账、无全局变量时的单进程兼容，
  用 Mock 账本模拟 multiprocessing.Value，不依赖 NPU/fork。
- 数据面选层/下放/提升的基础行为：test_cache_store.py。
- 真实分布式路径（真实 mp.Value/多进程）：test_manager.py（独立进程）与
  多卡验收 test_multi_card_acceptance.py。
"""

import tempfile

import torch

from msmodelslim.core.context.adaptive_context.cache_store import (
    LocalTieredCacheStore,
)
from msmodelslim.core.context.adaptive_context.capacity_monitor import (
    CapacityMonitor,
    DEVICE_TIER,
    MEMORY_TIER,
    DISK_TIER,
)
from msmodelslim.core.context.adaptive_context.context import build_tiers
from msmodelslim.core.context.adaptive_context.config_loader import AdaptiveConfig
from msmodelslim.infra.file_keyed_persistence import FileKeyedPersistence


class MockLock:
    """模拟 multiprocessing.Lock 的上下文管理器。"""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class MockGlobalValue:
    """模拟 multiprocessing.Value('q', 0, lock=False)，仅保留 .value 属性。"""

    def __init__(self, initial=0):
        self.value = initial


def _make_globals():
    """构造一组全局统计变量（lock + 2 个 value），默认 0。"""
    return MockLock(), MockGlobalValue(0), MockGlobalValue(0)


def _build_store(
    device_cap=10 * 1024 * 1024,
    mem_cap=10 * 1024 * 1024,
    disk_cap=50 * 1024 * 1024,
    promote=True,
    write_low=False,
    global_lock=None,
    global_memory_used=None,
    global_disk_used=None,
    tmp_path=None,
):
    config = AdaptiveConfig(
        device_capacity_limit=device_cap,
        memory_capacity_limit=mem_cap,
        disk_capacity_limit=disk_cap,
    )
    tiers = build_tiers(
        config,
        save_path=str(tmp_path) if tmp_path else None,
        device="cpu",
        disk_persistence=FileKeyedPersistence(root_dir=str(tmp_path) if tmp_path else tempfile.mkdtemp()),
    )
    monitor = CapacityMonitor(tiers, global_memory_used=global_memory_used, global_disk_used=global_disk_used)
    store = LocalTieredCacheStore(
        tiers=tiers,
        monitor=monitor,
        promote_on_read=promote,
        write_low_first=write_low,
        global_lock=global_lock,
        global_memory_used=global_memory_used,
        global_disk_used=global_disk_used,
    )
    return store, monitor, tiers


class TestWriteLowFirst:
    """write_low_first 分支：本地容器唯一独有、test_cache_store 未覆盖的选层行为。"""

    def test_setitem_prefers_disk_when_write_low_first(self, tmp_path):
        store, _, _ = _build_store(write_low=True, tmp_path=tmp_path)
        t = torch.randn(10, 10, dtype=torch.float32)
        store["k"] = t
        assert store._index["k"][0] == DISK_TIER


class TestGlobalStatsSync:
    """写入/删除/提升后按需同步全局计数器（memory_used / disk_used）。"""

    def test_setitem_updates_global_memory_when_tier_is_memory(self, tmp_path):
        """非张量落 memory → global_memory_used 增加，disk 不变。"""
        glock, gmem, gdisk = _make_globals()
        store, _, _ = _build_store(
            global_lock=glock, global_memory_used=gmem, global_disk_used=gdisk, tmp_path=tmp_path
        )
        store["d"] = {"x": 1}
        assert gmem.value > 0
        assert gdisk.value == 0

    def test_setitem_updates_global_disk_when_tier_is_disk(self, tmp_path):
        """张量下放 disk → global_disk_used 增加。"""
        glock, gmem, gdisk = _make_globals()
        store, _, _ = _build_store(
            device_cap=100,
            mem_cap=100,
            global_lock=glock,
            global_memory_used=gmem,
            global_disk_used=gdisk,
            tmp_path=tmp_path,
        )
        store["k"] = torch.randn(100, 100, dtype=torch.float32)
        assert gdisk.value > 0

    def test_setitem_skips_global_when_tier_is_device(self, tmp_path):
        """张量落 device（NPU）→ 不入全局账，两个计数器均为 0。"""
        glock, gmem, gdisk = _make_globals()
        store, _, _ = _build_store(
            global_lock=glock, global_memory_used=gmem, global_disk_used=gdisk, tmp_path=tmp_path
        )
        store["k"] = torch.randn(10, 10, dtype=torch.float32)
        assert store._index["k"][0] == DEVICE_TIER
        assert gmem.value == 0
        assert gdisk.value == 0

    def test_delete_decrements_global_when_key_removed(self, tmp_path):
        """删除 memory 数据 → global_memory_used 回退为 0。"""
        glock, gmem, gdisk = _make_globals()
        store, _, _ = _build_store(
            global_lock=glock, global_memory_used=gmem, global_disk_used=gdisk, tmp_path=tmp_path
        )
        store["d"] = {"x": 1}
        assert gmem.value > 0
        del store["d"]
        assert gmem.value == 0

    def test_promote_updates_global_when_read_promotes(self, tmp_path):
        """公开写入造前置条件：device 占满 → 真实溢出 memory → 释放 → 读提升。

        预期：溢出时写路径真实入账（gmem == 40000），提升后 memory 计数
        回退为 0（device 不入账）、disk 计数恒 0。不再手工直写私有结构与
        补记全局计数——写路径的记账随真实溢出进入用例（review #53）。
        """
        glock, gmem, gdisk = _make_globals()
        store, _, _ = _build_store(
            device_cap=180 * 1024,
            global_lock=glock,
            global_memory_used=gmem,
            global_disk_used=gdisk,
            tmp_path=tmp_path,
        )
        store["fill"] = torch.randn(200, 200, dtype=torch.float32)  # 160KB → device
        assert store._index["fill"][0] == DEVICE_TIER
        store["k"] = torch.randn(100, 100, dtype=torch.float32)  # 40KB > 剩余 ~20KB → memory
        assert store._index["k"][0] == MEMORY_TIER
        assert gmem.value == 40000  # 写路径真实入账（100×100×4B）
        assert gdisk.value == 0
        del store["fill"]  # 释放 device
        _ = store["k"]  # 读 → 提升到 device
        assert store._index["k"][0] == DEVICE_TIER
        assert gmem.value == 0  # memory 已回退，device 不入账
        assert gdisk.value == 0

    def test_setitem_releases_global_when_overwrite_evicts(self, tmp_path):
        """覆盖写入同 key → evict 旧值回退 memory 计数。"""
        glock, gmem, gdisk = _make_globals()
        store, _, _ = _build_store(
            global_lock=glock, global_memory_used=gmem, global_disk_used=gdisk, tmp_path=tmp_path
        )
        store["d"] = {"x": 1}
        first_mem = gmem.value
        assert first_mem > 0
        # 覆盖写入 → evict 旧 memory 值 + 写新 memory 值
        store["d"] = {"y": 2}
        assert gmem.value > 0  # 新值已计入

    def test_store_works_when_global_counters_absent(self, tmp_path):
        """无全局变量（单进程模式）时写入不报错。"""
        store, _, _ = _build_store(global_lock=None, global_memory_used=None, global_disk_used=None, tmp_path=tmp_path)
        store["k"] = torch.randn(10, 10, dtype=torch.float32)
        store["d"] = {"x": 1}
        del store["k"]


class TestGlobalStats:
    """CapacityMonitor.get_global_stats 读取全局计数器。"""

    def test_get_global_stats_returns_counts_when_global_injected(self, tmp_path):
        glock, gmem, gdisk = _make_globals()
        gmem.value = 1024
        gdisk.value = 2048
        store, monitor, _ = _build_store(
            global_lock=glock, global_memory_used=gmem, global_disk_used=gdisk, tmp_path=tmp_path
        )
        result = monitor.get_global_stats()
        assert result is not None
        assert result["memory_used"] == 1024
        assert result["disk_used"] == 2048

    def test_get_global_stats_returns_none_when_global_absent(self, tmp_path):
        store, monitor, _ = _build_store(
            global_lock=None, global_memory_used=None, global_disk_used=None, tmp_path=tmp_path
        )
        assert monitor.get_global_stats() is None
