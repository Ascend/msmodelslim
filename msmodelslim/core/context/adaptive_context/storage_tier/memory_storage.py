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

adaptive_context.storage_tier.MemoryStorage
=============================================

内存后端（CPU RAM）（review p15 拆分自 storage_tier.py）。

存 CPU ``torch.Tensor`` 与非张量数据，持有 Python 对象引用。
张量记账 ``tensor.nbytes``，非张量记账 ``len(pickle.dumps(value))``。
NPU 张量在 ``put`` 时自动 ``.cpu()``。
"""

import pickle  # nosec B403 - 缓存非张量对象序列化/反序列化，数据为本组件自写入
from typing import Any

from .storage_tier import StorageTier, _is_torch_tensor


class MemoryStorage(StorageTier):
    """内存后端，存 CPU ``torch.Tensor`` 与非张量数据。

    持有 Python 对象引用。张量记账 ``tensor.nbytes``，非张量记账
    ``len(pickle.dumps(value))``。NPU 张量在 ``put`` 时自动 ``.cpu()``。
    """

    supports_tensor = True
    supports_non_tensor = True

    def __init__(self, capacity_limit: int):
        super().__init__("memory", capacity_limit)
        self._store: dict = {}
        self._sizes: dict = {}
        self._used: int = 0

    @staticmethod
    def _sizeof(value: Any) -> int:
        if _is_torch_tensor(value):
            return value.nbytes
        if isinstance(value, bytes):
            return len(value)
        return len(pickle.dumps(value))

    def put(self, key: str, value: Any) -> int:
        if _is_torch_tensor(value) and value.device.type != "cpu":
            value = value.cpu()
        if isinstance(value, bytes):
            size = len(value)
        else:
            size = self._sizeof(value)
        if key in self._sizes:
            self._used -= self._sizes[key]
        self._store[key] = value
        self._sizes[key] = size
        self._used += size
        return size

    def get(self, key: str) -> Any:
        if key not in self._store:
            raise KeyError(key)
        value = self._store[key]
        # 非张量以 bytes 存储（pickle.dumps），读取时反序列化
        if isinstance(value, bytes):
            return pickle.loads(value)  # nosec B301
        return value

    def delete(self, key: str) -> int:
        if key not in self._store:
            raise KeyError(key)
        del self._store[key]
        size = self._sizes.pop(key)
        self._used -= size
        return size

    def contains(self, key: str) -> bool:
        return key in self._store

    def used(self) -> int:
        return self._used
