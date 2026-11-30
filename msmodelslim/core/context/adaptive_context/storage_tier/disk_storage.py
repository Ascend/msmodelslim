#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of Mulan PSL v2.
You may obtain a copy of the software at
http://license.coscl.org.cn/MulanPSL2
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------

adaptive_context.storage_tier.DiskStorage
==========================================

硬盘后端（review p15 拆分自 storage_tier.py）。

领域层职责：容量记账（``_sizes``/``_used``/``remaining``）与载荷类别簿记
（``_kinds``）。文件系统操作（文件名映射、safetensors/pickle 落盘、属主与
大小校验、删除）委托注入的 :class:`KeyedPersistence` 基础设施适配
（review #41，实现见 ``msmodelslim.infra.file_keyed_persistence``），
本模块不做任何文件系统操作。

张量以 safetensors 格式持久化、非张量以 pickle 字节载荷持久化（序列化在
本层完成，字节数与内存层口径一致）；同 key 张量↔非张量覆盖时，新载荷写
成功后清理旧类别载荷（先写后删，moni #21）。
"""

import pickle  # nosec B403 - 缓存非张量对象序列化/反序列化，数据为本组件自写入
from typing import Any

from .storage_tier import StorageTier, _is_torch_tensor
from .persistence import KeyedPersistence

KIND_TENSOR = "tensor"
KIND_NON_TENSOR = "non_tensor"


class DiskStorage(StorageTier):
    """硬盘后端：容量记账 + 委托按键持久化基础设施。

    - 张量：``.cpu()`` 后经持久化适配以 safetensors 格式落盘，记账实际字节数；
    - 非张量：pickle 序列化为字节载荷原样落盘；
    - 同 key 张量↔非张量覆盖：新载荷写成功后清理旧类别载荷（先写后删，
      容器层同层覆盖跳过物理删除，对侧清理由本层保证，moni #21）。
    """

    supports_tensor = True
    supports_non_tensor = True

    def __init__(self, capacity_limit: int, persistence: KeyedPersistence):
        super().__init__("disk", capacity_limit, root_dir=getattr(persistence, "root_dir", None))
        self._persistence = persistence
        self._sizes: dict = {}
        self._kinds: dict = {}
        self._used: int = 0

    def put(self, key: str, value: Any) -> int:
        if _is_torch_tensor(value):
            tensor = value.cpu() if value.device.type != "cpu" else value
            size = self._persistence.save_tensor(key, tensor)
            kind = KIND_TENSOR
        else:
            payload = value if isinstance(value, bytes) else pickle.dumps(value)
            size = self._persistence.save_bytes(key, payload)
            kind = KIND_NON_TENSOR
        # 先写后删：新载荷写成功后清理旧类别载荷（同 key 跨类型覆盖，
        # moni #21；容器层同层覆盖跳过物理删除，对侧清理由本层保证）
        old_kind = self._kinds.get(key)
        if old_kind is not None and old_kind != kind:
            if old_kind == KIND_TENSOR:
                self._persistence.delete_tensor(key)
            else:
                self._persistence.delete_bytes(key)
        if key in self._sizes:
            self._used -= self._sizes[key]
        self._sizes[key] = size
        self._kinds[key] = kind
        self._used += size
        return size

    def get(self, key: str) -> Any:
        kind = self._kinds.get(key)
        if kind is None:
            raise KeyError(key)
        if kind == KIND_TENSOR:
            return self._persistence.load_tensor(key)
        return pickle.loads(self._persistence.load_bytes(key))  # nosec B301 - 已校验属主和大小

    def delete(self, key: str) -> int:
        if key not in self._sizes:
            raise KeyError(key)
        size = self._sizes.pop(key)
        self._kinds.pop(key, None)
        self._used -= size
        self._persistence.delete_tensor(key)
        self._persistence.delete_bytes(key)
        return size

    def contains(self, key: str) -> bool:
        """键是否可读：以进程内簿记为准（review #47 判据统一）。

        磁盘文件存在性（exists_*）跨运行后包含残留文件——账本没有的键
        get 必然 KeyError，contains 不得宣称其存在。两判据当前行为等价
        （键含每轮随机的 store_id），本改动为未来键复用关闭语义地雷。
        """
        return key in self._kinds

    def used(self) -> int:
        return self._used
