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

adaptive_context.namespace
==========================

:class:`AdaptiveNamespace` 继承 :class:`BaseNamespace`，将 state 与 debug 均替换为
:class:`TieredCacheStore` / :class:`DebugTieredStore`，共享同一组三级后端与容量监测。
"""

from typing import Callable, Optional

from msmodelslim.core.context.base import BaseNamespace
from msmodelslim.core.context.interface import IValidatedState

from .cache_store import TieredCacheStore, DebugTieredStore
from .capacity_monitor import CapacityMonitor


class AdaptiveNamespace(BaseNamespace):
    """state/debug 均使用 :class:`TieredCacheStore` 的命名空间。

    Args:
        enable_debug: 是否开启 debug 记录。
        tiers: 共享的三级后端 ``{"device":..., "memory":..., "disk":...}``。
        monitor: 共享的容量监测器。
        state_factory: state 的 dict 工厂（本地默认创建 TieredCacheStore；
            分布式时注入创建 LocalTieredCacheStore 的工厂）。
        debug_factory: debug 的 dict 工厂（本地默认创建 DebugTieredStore；
            分布式时注入创建 DebugTieredStore 的工厂）。
    """

    def __init__(
        self,
        enable_debug: bool,
        tiers: dict,
        monitor: CapacityMonitor,
        state_promote_on_read: bool = True,
        state_factory: Optional[Callable[[], IValidatedState]] = None,
        debug_factory: Optional[Callable[[], IValidatedState]] = None,
    ) -> None:
        self._tiers = tiers
        self._monitor = monitor
        self._state_promote_on_read = state_promote_on_read
        self._state_factory = state_factory
        self._debug_factory = debug_factory
        self._enable_debug = enable_debug
        super().__init__(enable_debug=enable_debug, dict_factory=self._default_state_factory)
        self._debug = self._default_debug_factory() if debug_factory is None else debug_factory()

    def _default_state_factory(self) -> IValidatedState:
        if self._state_factory is not None:
            return self._state_factory()
        return TieredCacheStore(
            tiers=self._tiers,
            monitor=self._monitor,
            promote_on_read=self._state_promote_on_read,
            write_low_first=False,
        )

    def _default_debug_factory(self) -> IValidatedState:
        if self._debug_factory is not None:
            return self._debug_factory()
        return DebugTieredStore(
            tiers=self._tiers,
            monitor=self._monitor,
            enable_debug=self._enable_debug,
        )

    @property
    def state(self) -> IValidatedState:
        return self._state

    @property
    def debug(self) -> IValidatedState:
        return self._debug

    def __repr__(self) -> str:
        return "%s(state=%s, debug=%s)" % (self.__class__.__name__, self._state, self._debug)
