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

adaptive_context.factory
========================

:class:`AdaptiveContextFactory`：根据 ``is_distributed`` 创建本地或分布式上下文。

设计要点：
- 分布式场景（``is_distributed=True``）时，工厂统一创建全局账本
  （``mp.Lock`` + 2 个 ``mp.Value``）并注入 :class:`AdaptiveSharedContext`，
  保证各 rank 容量协调可用。
- device / device_indices 由上层（CLI ``--device``）传入，不再从 config.ini 读。
"""

from typing import List, Optional

from msmodelslim.core.context.interface import IContext, IContextFactory
from msmodelslim.utils.exception import SchemaValidateError
from msmodelslim.utils.logging import get_logger

from .config_loader import AdaptiveConfig

logger = get_logger()


class AdaptiveContextFactory(IContextFactory):
    """自适应上下文工厂。

    Args:
        enable_debug: 是否开启 debug 记录。
        context_type: 上下文类型，``"default"`` 走存量逻辑，``"adaptive"`` 走本组件。
        config: 自适应配置；留空则从 ``config.ini`` 加载。
        save_path: 量化权重保存路径，用于推断硬盘缓存根目录。
        device: 显式设备号（单卡由 CLI ``--device`` 注入）。
        device_indices: 多卡卡号映射（如 ``[0,1,2,3]``），支持非连续映射屏蔽故障卡。
    """

    def __init__(
        self,
        enable_debug: bool = False,
        context_type: str = "default",
        config: Optional[AdaptiveConfig] = None,
        save_path: Optional[str] = None,
        device: Optional[str] = None,
        device_indices: Optional[List[int]] = None,
        disk_persistence=None,
    ) -> None:
        self.enable_debug = enable_debug
        self.context_type = context_type
        self.config = config
        self.save_path = save_path
        self.device = device
        self.device_indices = device_indices
        self.disk_persistence = disk_persistence

    def create(self, is_distributed: bool = False) -> IContext:
        if self.context_type != "adaptive":
            raise SchemaValidateError(
                "AdaptiveContextFactory only supports context_type='adaptive', got %r." % self.context_type,
                action="Use ContextFactory for 'default', or pass context_type='adaptive'.",
            )
        if is_distributed:
            return self._create_distributed()
        return self._create_local()

    def _create_local(self) -> IContext:
        from .context import AdaptiveLocalContext

        return AdaptiveLocalContext(
            enable_debug=self.enable_debug,
            config=self.config,
            save_path=self.save_path,
            device=self.device,
            disk_persistence=self.disk_persistence,
        )

    def _create_distributed(self) -> IContext:
        import multiprocessing as mp

        from .shared_context import AdaptiveSharedContext

        # 工厂统一创建全局账本（mp.Lock + 2 个 mp.Value），pickle 下发子进程
        ctx = mp.get_context("spawn")
        global_lock = ctx.Lock()
        global_memory_used = ctx.Value("q", 0, lock=False)
        global_disk_used = ctx.Value("q", 0, lock=False)
        logger.info(
            "AdaptiveContextFactory: creating AdaptiveSharedContext with global accounting (device_indices=%s)",
            self.device_indices,
        )
        return AdaptiveSharedContext(
            enable_debug=self.enable_debug,
            config=self.config,
            save_path=self.save_path,
            global_lock=global_lock,
            global_memory_used=global_memory_used,
            global_disk_used=global_disk_used,
            device_indices=self.device_indices,
            disk_persistence=self.disk_persistence,
        )
