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

adaptive_context.cache_store.LocalTieredCacheStore
===================================================

分布式场景下每个 rank 本地使用的三级缓存容器（review p16 拆分自 cache_store.py）。

数据读写全部在本地 tiers 完成（零 IPC）。通过覆写基类钩子
:meth:`TieredCacheStore._post_write` / :meth:`TieredCacheStore._post_delete`
同步全局计数器（模板方法模式，消除原 4 个重写方法的复制粘贴代码）。

可选注入 ``global_lock`` + ``global_memory_used`` / ``global_disk_used``
（:class:`multiprocessing.Value`）：写入/删除/提升涉及 memory/disk 层时，
按需持全局锁更新两个全局计数器，供其他 rank 选层时感知全局水位做跃迁决策。

同步策略（详见设计文档 3.6.6 及第 9 章"设计约束"）：

- 非分布式场景：三个全局对象传 ``None``，:meth:`_update_global` 直接跳过，零开销。
- device 层（本地 NPU）不入全局账，跳过全局锁。
- 锁顺序统一为 ``self._lock → global_lock``（按需），所有更新计数路径一致，无死锁。
- ``global_lock`` 临界区仅 ``value += size`` 一行，持锁纳秒级。
- ``select_tier`` 不持全局锁，读 ``mp.Value.value`` 为 64 位原子读不撕裂，仅可能
  读到稍过期水位（软超容可接受，容量为软上限）。
"""

from typing import Any, Dict, Optional

from ..capacity_monitor import (
    CapacityMonitor,
    DEVICE_TIER,
    MEMORY_TIER,
    DISK_TIER,
)
from ..storage_tier import StorageTier
from .tiered_cache_store import TieredCacheStore


class LocalTieredCacheStore(TieredCacheStore):
    """分布式场景下每个 rank 本地使用的三级缓存容器。

    数据读写全部在本地 tiers 完成（零 IPC）。覆写 ``_post_write``/``_post_delete``
    钩子，在基类写/删路径的对应位置同步全局计数器（模板方法模式）。
    """

    def __init__(
        self,
        tiers: Dict[str, StorageTier],
        monitor: CapacityMonitor,
        promote_on_read: bool = True,
        write_low_first: bool = False,
        store_id: Optional[str] = None,
        global_lock: Any = None,
        global_memory_used: Any = None,
        global_disk_used: Any = None,
    ) -> None:
        super().__init__(
            tiers=tiers,
            monitor=monitor,
            promote_on_read=promote_on_read,
            write_low_first=write_low_first,
            store_id=store_id,
        )
        self._global_lock = global_lock  # mp.Lock()，非分布式传 None
        self._global_memory_used = global_memory_used  # mp.Value('q', 0, lock=False)
        self._global_disk_used = global_disk_used  # mp.Value('q', 0, lock=False)

    def _update_global(self, tier: str, size: int, sign: int) -> None:
        """按需更新全局计数器。

        非分布式（``global_lock is None``）或 device 层直接跳过；
        其余在已持有的 ``self._lock`` 内按需取 ``global_lock`` 更新对应计数器。
        """
        if self._global_lock is None or tier == DEVICE_TIER:
            return
        with self._global_lock:
            if tier == MEMORY_TIER:
                self._global_memory_used.value += sign * size
            elif tier == DISK_TIER:
                self._global_disk_used.value += sign * size

    def _post_write(self, tier: str, size: int) -> None:
        """基类写入钩子：同步全局计数器 +1。"""
        self._update_global(tier, size, +1)

    def _post_delete(self, tier: str, size: int) -> None:
        """基类删除钩子：同步全局计数器 -1。"""
        self._update_global(tier, size, -1)
