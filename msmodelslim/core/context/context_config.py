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

上下文工厂配置类（评审意见：统一工厂输入差异较大，以配置类承载差异）。

改造背景：``ContextFactory.__init__`` 原为 6 参数并集（save_path/device/
device_indices/disk_persistence 仅 adaptive 使用），default 调用方被迫
看见 adaptive 专属参数。改为按类型承载：基类只含通用参数，adaptive 专属
参数收进 ``AdaptiveContextConfig`` 子类，工厂按 Config 类型分发。

值来源链不变：context_type/三级容量仍读 ``config.ini``
（``load_adaptive_config()``）；``disk_persistence`` 由调用方经
``load_adaptive_config().resolve_disk_dir()`` 构造后注入。
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional

if TYPE_CHECKING:
    from msmodelslim.core.context.adaptive_context.storage_tier.persistence import KeyedPersistence


@dataclass
class ContextConfig:
    """default 上下文配置基类（LocalDictContext / SharedDictContext 场景）。"""

    enable_debug: bool = False


@dataclass
class AdaptiveContextConfig(ContextConfig):
    """adaptive 上下文专属配置（三级缓存 + 结果区场景）。

    磁盘持久化目录由 ``load_adaptive_config().resolve_disk_dir(save_path)``
    推断后以 ``disk_persistence`` 注入——本类不自行读 config.ini。

    CLI args 到本配置的映射由组合根（CLI main）完成：core 层不感知
    CLI 产物（args/Namespace），保持依赖方向由上层指向下层
    （评审意见：from_args 直接穿透 args 造成分层倒置，已删除）。
    """

    save_path: str = None
    device: Optional[str] = None
    device_indices: Optional[List[int]] = None
    disk_persistence: Optional["KeyedPersistence"] = None
