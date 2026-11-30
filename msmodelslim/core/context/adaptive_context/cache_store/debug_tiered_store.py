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

adaptive_context.cache_store.DebugTieredStore
==============================================

debug 变体（review p16 拆分自 cache_store.py）。

写多读少 → 写低优先、读不提升；仅 rank0 写入。
"""

from typing import Dict, Optional

from msmodelslim.utils.distributed import is_rank_zero

from ..capacity_monitor import CapacityMonitor
from ..storage_tier import StorageTier
from .tiered_cache_store import TieredCacheStore


class DebugTieredStore(TieredCacheStore):
    """debug 变体：写多读少 → 写低优先、读不提升；仅 rank0 写入。

    构造时固定 ``promote_on_read=False, write_low_first=True``，并在
    ``__setitem__`` 增加 ``enable_debug and is_rank_zero()`` 守卫（与现有
    :class:`DebugDict` 一致）。
    """

    def __init__(
        self,
        tiers: Dict[str, StorageTier],
        monitor: CapacityMonitor,
        enable_debug: bool,
        store_id: Optional[str] = None,
    ) -> None:
        super().__init__(
            tiers=tiers,
            monitor=monitor,
            promote_on_read=False,
            write_low_first=True,
            store_id=store_id,
        )
        self._enable_debug = enable_debug

    def __setitem__(self, key, value) -> None:
        if self._enable_debug and is_rank_zero():
            super().__setitem__(key, value)
