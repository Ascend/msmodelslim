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

adaptive_context.context
========================

本地单进程 :class:`AdaptiveLocalContext`。

设计要点：
- 三级后端在 context 层构建一次，所有 namespace 共享（全局容量）。
- namespace 间键空间通过 ``TieredCacheStore.store_id`` 隔离。
- 分布式上下文见 :mod:`adaptive_context.shared_context`。
"""

from typing import Callable, Optional

from msmodelslim.core.context.base import BaseContext
from msmodelslim.core.context.interface import INamespace

from .capacity_monitor import CapacityMonitor, DEVICE_TIER, MEMORY_TIER, DISK_TIER
from .config_loader import AdaptiveConfig, load_adaptive_config
from .namespace import AdaptiveNamespace
from .storage_tier import DeviceStorage, MemoryStorage, DiskStorage
from .storage_tier.persistence import KeyedPersistence
from msmodelslim.utils.exception import SchemaValidateError
from msmodelslim.utils.logging import get_logger

logger = get_logger()


def build_tiers(
    config: AdaptiveConfig,
    save_path: Optional[str] = None,
    device: Optional[str] = None,
    *,
    device_resolver: Optional[Callable[[], str]] = None,
    disk_persistence: KeyedPersistence,
) -> dict:
    """根据配置构建三级 ``StorageTier``。

    Args:
        config: 自适应配置。
        save_path: 落盘根目录。
        device: 显式指定 NPU 设备号（单卡由 CLI --device 注入，分布式按 rank 绑卡）；
            留空则默认 ``npu:0``。
        device_resolver: 惰性卡号解析回调（review #43）：分布式路径传入后 device 层
            每次访问现解析，绑定推迟到分布式环境就绪之后；与 ``device`` 二选一。
        disk_persistence: 磁盘层"按键持久化"基础设施适配（必填，review #41：
            领域层不直接 new 基础设施，由组合根注入实现）。
    """
    if disk_persistence is None:
        raise SchemaValidateError(
            "Adaptive context requires an injected disk_persistence (KeyedPersistence).",
            action="Construct FileKeyedPersistence(root_dir=...) at the composition root and pass it in.",
        )
    device_tier = DeviceStorage(
        capacity_limit=config.device_capacity_limit,
        device=device or "npu:0",
        device_resolver=device_resolver,
    )
    memory = MemoryStorage(capacity_limit=config.memory_capacity_limit)
    disk = DiskStorage(
        capacity_limit=config.disk_capacity_limit,
        persistence=disk_persistence,
    )
    return {DEVICE_TIER: device_tier, MEMORY_TIER: memory, DISK_TIER: disk}


class AdaptiveLocalContext(BaseContext):
    """单进程自适应上下文。

    三级后端与容量监测在构造时建立一次，所有 namespace 共享。
    """

    def __init__(
        self,
        enable_debug: bool = False,
        config: Optional[AdaptiveConfig] = None,
        save_path: Optional[str] = None,
        device: Optional[str] = None,
        disk_persistence: Optional[KeyedPersistence] = None,
    ) -> None:
        super().__init__(enable_debug=enable_debug)
        self._config = config or load_adaptive_config()
        self._save_path = save_path
        self._tiers = build_tiers(self._config, save_path, device=device, disk_persistence=disk_persistence)
        self._monitor = CapacityMonitor(self._tiers)

    def _make_namespace(self) -> AdaptiveNamespace:
        return AdaptiveNamespace(
            enable_debug=self._enable_debug,
            tiers=self._tiers,
            monitor=self._monitor,
            state_promote_on_read=self._config.state_promote_on_read,
        )

    def __getitem__(self, key: str) -> INamespace:
        if key not in self._namespaces:
            self._namespaces[key] = self._make_namespace()
        return self._namespaces[key]

    def __repr__(self) -> str:
        return "%s(namespaces=%s)" % (self.__class__.__name__, list(self._namespaces.keys()))
