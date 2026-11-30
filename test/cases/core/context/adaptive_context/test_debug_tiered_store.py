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

test_debug_tiered_store
=======================

DebugTieredStore 镜像用例（review #59 逐文件镜像口径，自 test_cache_store.py
迁移）：debug 变体的写低优先与 debug 关闭直通行为。
"""

import torch

from msmodelslim.core.context.adaptive_context.capacity_monitor import (
    CapacityMonitor,
    DEVICE_TIER,
    MEMORY_TIER,
    DISK_TIER,
)
from msmodelslim.core.context.adaptive_context.storage_tier.disk_storage import DiskStorage
from msmodelslim.core.context.adaptive_context.storage_tier.device_storage import DeviceStorage
from msmodelslim.core.context.adaptive_context.storage_tier.memory_storage import MemoryStorage
from msmodelslim.core.context.adaptive_context.cache_store.debug_tiered_store import DebugTieredStore
from msmodelslim.infra.file_keyed_persistence import FileKeyedPersistence


def _build_debug_store(tmp_disk_dir, enable_debug):
    tiers = {
        DEVICE_TIER: DeviceStorage(capacity_limit=1024 * 1024, device="cpu"),
        MEMORY_TIER: MemoryStorage(capacity_limit=1024 * 1024),
        DISK_TIER: DiskStorage(
            capacity_limit=10 * 1024 * 1024, persistence=FileKeyedPersistence(root_dir=tmp_disk_dir)
        ),
    }
    monitor = CapacityMonitor(tiers)
    return DebugTieredStore(tiers, monitor, enable_debug=enable_debug)


class TestDebugTieredStore:
    def test_debug_store_prefers_low_tier_when_writing(self, tmp_disk_dir):
        """场景：debug write_low_first。预期：张量优先 disk。"""
        store = _build_debug_store(tmp_disk_dir, enable_debug=True)
        store["k"] = torch.randn(10, 10, dtype=torch.float32)
        assert store._index["k"][0] == DISK_TIER

    def test_debug_store_skips_write_when_debug_disabled(self, tmp_disk_dir):
        """场景：enable_debug=False。预期：不写入。"""
        store = _build_debug_store(tmp_disk_dir, enable_debug=False)
        store["k"] = 1
        assert len(store) == 0
