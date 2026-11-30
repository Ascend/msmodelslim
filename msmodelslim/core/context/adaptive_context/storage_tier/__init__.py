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

adaptive_context.storage_tier
=============================

三级存储后端包（review p15：由单文件 storage_tier.py 拆分为包结构）：

- :class:`StorageTier`：抽象基类（``StorageTier.py``）
- :class:`DeviceStorage`：片上内存（NPU HBM），仅存 ``torch.Tensor``（``DeviceStorage.py``）
- :class:`MemoryStorage`：内存（CPU RAM），持有 Python 对象引用（``MemoryStorage.py``）
- :class:`DiskStorage`：硬盘，safetensors/pickle 落盘（``DiskStorage.py``）

对外接口与拆分前完全一致（re-export），所有 import 无需修改。
容量管理为软上限累加：仅统计 context 自身 ``put`` 进来的数据大小。

线程安全约定：
    后端 ``put/get/delete/contains/used`` **自身不做并发保护**，并发安全由上层
    :class:`TieredCacheStore` 的 ``_lock`` 统一负责。请勿绕过容器层直接调用后端方法。
    设计依据见 review p10：容器 RLock 已串行化所有读写路径，内层 Lock 永远无竞争对象。
"""

from .storage_tier import StorageTier, _is_torch_tensor
from .device_storage import DeviceStorage
from .memory_storage import MemoryStorage
from .disk_storage import DiskStorage
from .persistence import KeyedPersistence

__all__ = [
    "StorageTier",
    "DeviceStorage",
    "MemoryStorage",
    "DiskStorage",
    "KeyedPersistence",
    "_is_torch_tensor",
]
