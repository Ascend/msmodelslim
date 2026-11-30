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

上下文工厂（评审意见改造：以配置类承载差异，签名收窄为 ``create(config)``）。

改造前 ``__init__`` 为 6 参数并集（save_path/device/device_indices/
disk_persistence 仅 adaptive 使用），default 调用方被迫看见 adaptive 专属
参数；改为构造时绑定 ``ContextConfig``，``create(is_distributed)`` 签名
不变——service 注入接口（``IContextFactory``）零改动。
"""

from typing import Optional

from msmodelslim.core.context.context_config import AdaptiveContextConfig, ContextConfig
from msmodelslim.core.context.interface import IContext, IContextFactory


class ContextFactory(IContextFactory):
    """上下文工厂：构造时绑定 ``ContextConfig``，按 Config 类型分发。

    Args:
        config: 上下文配置。缺省为 ``ContextConfig()``（default 路径）；
            adaptive 场景传 ``AdaptiveContextConfig``（由组合根构造）。
    """

    def __init__(self, config: Optional[ContextConfig] = None):
        self.config = config or ContextConfig()

    def create(self, is_distributed: bool = False) -> IContext:
        """Create a context instance.

        Args:
            is_distributed: Whether to create a distributed context for multi-process scenarios.

        Returns:
            IContext: LocalDictContext / SharedDictContext（default）或
            AdaptiveLocalContext / AdaptiveSharedContext（adaptive，按 Config 类型分发）。
        """
        if isinstance(self.config, AdaptiveContextConfig):
            from msmodelslim.core.context.adaptive_context import AdaptiveContextFactory

            factory = AdaptiveContextFactory(
                enable_debug=self.config.enable_debug,
                context_type="adaptive",
                save_path=self.config.save_path,
                device=self.config.device,
                device_indices=self.config.device_indices,
                disk_persistence=self.config.disk_persistence,
            )
            return factory.create(is_distributed=is_distributed)

        if is_distributed:
            from msmodelslim.core.context.shared_dict_context.context import SharedDictContext

            return SharedDictContext(enable_debug=self.config.enable_debug)
        from msmodelslim.core.context.local_dict_context.context import LocalDictContext

        return LocalDictContext(enable_debug=self.config.enable_debug)
