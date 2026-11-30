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

adaptive_context.shared_context
===============================

多进程自适应上下文 :class:`AdaptiveSharedContext`，直接继承 :class:`BaseContext`。

每个 rank 在本地构建完整三级后端（device 绑本 rank NPU、memory/disk 本地），
数据读写全部在本地完成（零 IPC）；server 端仅维持跨进程 dict 能力 +
统计变量容器，client 写入/删除后同步本 rank 用量到统计变量，供全局水位
协调。详见设计文档 3.6.6 及第 9 章"设计约束"。
"""

from typing import Any, List, Optional

from msmodelslim.core.context.base import BaseContext
from msmodelslim.core.context.interface import INamespace

from .capacity_monitor import CapacityMonitor
from .config_loader import AdaptiveConfig, load_adaptive_config
from .namespace import AdaptiveNamespace
from .cache_store import LocalTieredCacheStore, DebugTieredStore
from .context import build_tiers
from msmodelslim.utils.logging import get_logger

logger = get_logger()


class AdaptiveSharedContext(BaseContext):
    """多进程自适应上下文，复用 :class:`AdaptiveManager`（Peercred IPC）。

    每个 rank 在本地构建完整三级后端（device 绑本 rank NPU、memory/disk 本地），
    数据读写全部在本地完成（零 IPC）；server 端仅维持跨进程 dict 能力 +
    统计变量容器，client 写入/删除后同步本 rank 用量到统计变量，供全局水位
    协调。详见设计文档 3.6.6 及第 9 章"设计约束"。
    """

    def __init__(
        self,
        enable_debug: bool = False,
        config: Optional[AdaptiveConfig] = None,
        save_path: Optional[str] = None,
        server_address: Optional[str] = None,
        global_lock: Any = None,
        global_memory_used: Any = None,
        global_disk_used: Any = None,
        device_indices: Optional[List[int]] = None,
        disk_persistence=None,
    ) -> None:
        from .manager import AdaptiveManager

        super().__init__(enable_debug=enable_debug)
        self._config = config or load_adaptive_config()
        self._save_path = save_path
        # server_address 传入 → client 模式（连接已有 server，不 fork，避免 NPU+fork 冲突）
        # server_address 不传 → server 模式（fork server，需在 NPU 初始化前调用）
        self._manager = AdaptiveManager(self._config, save_path, address=server_address)
        self._manager.start()
        # 低频结果区（#62）：经 Peercred validated_dict 容器跨进程发布/拉取分析结果。
        # 仅低频小载荷；激活数据面仍为本地三级缓存零 IPC。子进程经 pickle 下发的
        # proxy 重连 server 即可用（无状态代理）。
        self._result_store = self._manager.validated_dict()
        # 全局统计变量（mp.Lock + 2 个 mp.Value，主进程创建，pickle 下发子进程）。
        # 非分布式场景传 None，LocalTieredCacheStore._update_global 直接跳过，零开销。
        self._global_lock = global_lock
        self._global_memory_used = global_memory_used
        self._global_disk_used = global_disk_used
        # 非连续卡映射（如屏蔽故障卡用 [0,2,3]）：rank i 实际用 device_indices[i] 号卡。
        # 不传时退回 rank i ↔ npu:i 的连续假设（既有行为）。
        self._device_indices = device_indices
        # 本地完整三级后端（device 绑本 rank 的 NPU）
        self._disk_persistence = disk_persistence
        self._tiers = build_tiers(
            self._config, save_path, device_resolver=self._resolve_local_npu_device, disk_persistence=disk_persistence
        )
        self._monitor = CapacityMonitor(
            self._tiers,
            global_memory_used=global_memory_used,
            global_disk_used=global_disk_used,
        )

    @property
    def server_address(self) -> str:
        """返回 server 的 socket 地址（主进程创建后传给子进程做 client 连接）。"""
        return self._manager.address

    @property
    def result_zone(self):
        """低频结果区（#62）：跨进程发布/拉取分析结果（原样载荷，无业务语义）。

        仅低频小载荷走此通道；激活数据面维持本地三级缓存（零 IPC）。
        多 rank 均值合并等业务语义由消费方处理（拍板 D4）。
        """
        from .result_zone import ResultZone

        return ResultZone(self._result_store)

    def __getitem__(self, key: str) -> INamespace:
        if key not in self._namespaces:
            self._namespaces[key] = self._make_namespace()
        return self._namespaces[key]

    def __repr__(self) -> str:
        return "%s(namespaces=%s)" % (self.__class__.__name__, list(self._namespaces.keys()))

    def _resolve_local_npu_device(self) -> str:
        """返回本 rank 的 NPU 设备号。

        分布式初始化后：
        - 传了 device_indices（如 [0,2,3]）→ 用 device_indices[rank] 取实际卡
          （支持非连续映射，可屏蔽故障卡）
        - 未传 → 退回 rank i ↔ npu:i 的连续假设（既有行为）
        否则默认 ``npu:0``。
        """
        try:
            import torch.distributed as dist

            if dist.is_initialized():
                rank = dist.get_rank()
                if self._device_indices is not None and rank < len(self._device_indices):
                    return "npu:%d" % self._device_indices[rank]
                return "npu:%d" % rank
        except Exception:  # pylint: disable=broad-except
            logger.debug("resolve local npu device failed, fallback to npu:0", exc_info=True)
        return "npu:0"

    def _make_namespace(self) -> AdaptiveNamespace:
        state_store = LocalTieredCacheStore(
            tiers=self._tiers,
            monitor=self._monitor,
            promote_on_read=self._config.state_promote_on_read,
            write_low_first=False,
            global_lock=self._global_lock,
            global_memory_used=self._global_memory_used,
            global_disk_used=self._global_disk_used,
        )
        debug_store = DebugTieredStore(
            tiers=self._tiers,
            monitor=self._monitor,
            enable_debug=self._enable_debug,
        )
        return AdaptiveNamespace(
            enable_debug=self._enable_debug,
            tiers=self._tiers,
            monitor=self._monitor,
            state_promote_on_read=self._config.state_promote_on_read,
            state_factory=lambda: state_store,
            debug_factory=lambda: debug_store,
        )

    def shutdown(self) -> None:
        if hasattr(self, "_manager") and self._manager is not None:
            self._manager.shutdown()

    def __getstate__(self):
        """pickle 支持：排除不可序列化的 _manager/_tiers，子进程重建。

        照搬 SharedDictContext 模式：保存 server address，
        子进程 __setstate__ 后用 address 重连 manager（client 模式）+ 重建 _tiers。
        """
        state = self.__dict__.copy()
        state["_server_address"] = self._manager.address if self._manager else None
        state["_manager"] = None
        state["_tiers"] = None
        state["_monitor"] = None
        state["_namespaces"] = {}
        return state

    def __setstate__(self, state):
        """子进程反序列化：用 address 重连 manager + 重建本地 _tiers。"""
        self.__dict__.update(state)
        from .manager import AdaptiveManager

        addr = getattr(self, "_server_address", None)
        self._manager = AdaptiveManager(self._config, self._save_path, address=addr)
        self._manager.start()  # client 模式：连接已有 server，不 fork
        self._tiers = build_tiers(
            self._config,
            self._save_path,
            # review #43：反序列化必然早于 init_process_group，此处不可定格卡号——
            # 传惰性解析器，device 层每次访问现解析，绑定推迟到分布式就绪之后。
            device_resolver=self._resolve_local_npu_device,
            disk_persistence=getattr(self, "_disk_persistence", None),
        )
        self._monitor = CapacityMonitor(
            self._tiers,
            global_memory_used=self._global_memory_used,
            global_disk_used=self._global_disk_used,
        )

    def __del__(self):
        try:
            self.shutdown()
        except Exception:  # nosec B110 - 析构期吞异常避免抛出
            pass
