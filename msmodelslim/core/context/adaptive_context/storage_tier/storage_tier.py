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

adaptive_context.storage_tier.StorageTier
=========================================

单级存储后端抽象基类（review p15 拆分自 storage_tier.py）。

所有后端以字符串 ``key`` 为索引，提供 ``put/get/delete/contains/used`` 能力。
容量上限 ``capacity_limit`` 为字节，``used()`` 为当前已用字节，``remaining()``
为剩余字节（不低于 0）。

线程安全约定：
    后端 ``put/get/delete/contains/used`` **自身不做并发保护**，并发安全由上层
    :class:`TieredCacheStore` 的 ``_lock`` 统一负责。请勿绕过容器层直接调用后端方法。
    设计依据见 review p10：容器 RLock 已串行化所有读写路径，内层 Lock 永远无竞争对象。
"""

from abc import ABC, abstractmethod
from typing import Any, Optional

import torch


def _is_torch_tensor(value: Any) -> bool:
    return isinstance(value, torch.Tensor)


class StorageTier(ABC):
    """单级存储后端抽象。

    Attributes:
        tier_name: 层标识，``"device"`` / ``"memory"`` / ``"disk"``。
        capacity_limit: 容量上限（字节）。
        supports_tensor: 是否可存张量。
        supports_non_tensor: 是否可存非张量。
    """

    tier_name: str = ""
    supports_tensor: bool = True
    supports_non_tensor: bool = True

    def __init__(self, tier_name: str, capacity_limit: int, root_dir: Optional[str] = None):
        self.tier_name = tier_name
        self.capacity_limit = int(capacity_limit)
        self.root_dir = root_dir

    @abstractmethod
    def put(self, key: str, value: Any) -> int:
        """存入数据，返回占用字节数。"""

    @abstractmethod
    def get(self, key: str) -> Any:
        """读取数据，不改变存储位置。键不存在时抛 ``KeyError``。"""

    @abstractmethod
    def delete(self, key: str) -> int:
        """删除数据，返回释放字节数。键不存在时抛 ``KeyError``。"""

    @abstractmethod
    def contains(self, key: str) -> bool:
        """键是否存在。"""

    @abstractmethod
    def used(self) -> int:
        """当前已用字节数。"""

    def remaining(self) -> int:
        return max(self.capacity_limit - self.used(), 0)

    def probe(self, size: int) -> bool:
        """探测本层当前是否可物理容纳 size 字节（读时提升失败冷却的判断依据）。

        默认 True（内存层 dict 赋值不因容量失败，OOM 由系统 killer 处理）；
        device 层覆写为物理 HBM 探测。
        """
        return True

    def __contains__(self, key: str) -> bool:
        return self.contains(key)
