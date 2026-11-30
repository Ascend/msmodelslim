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

adaptive_context.cache_store
============================

三级缓存调度器包（review p16：由单文件 cache_store.py 拆分为包结构）：

- :class:`TieredCacheStore`：单进程基类，三级选层/驱逐/读时提升（``TieredCacheStore.py``）
- :class:`DebugTieredStore`：debug 变体，写低优先、仅 rank0 写（``DebugTieredStore.py``）
- :class:`LocalTieredCacheStore`：分布式变体，全局计数器同步（``LocalTieredCacheStore.py``）

对外接口与拆分前完全一致（re-export），所有 import 无需修改。

并发约定（review p10）：
    容器 ``_lock``（RLock）是本组件唯一的并发保护点；
    后端 :class:`StorageTier` 自身不加锁，请勿绕过容器层直接调用后端。
"""

from .tiered_cache_store import TieredCacheStore
from .debug_tiered_store import DebugTieredStore
from .local_tiered_cache_store import LocalTieredCacheStore

__all__ = [
    "TieredCacheStore",
    "DebugTieredStore",
    "LocalTieredCacheStore",
]
