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

adaptive_context.storage_tier.DeviceStorage
============================================

片上内存后端（NPU HBM），仅存 ``torch.Tensor``（review p15 拆分自 storage_tier.py）。

张量经 ``.to(device)`` 迁移至目标设备后以引用持有；记账 ``tensor.nbytes``。
非张量数据写入将抛出 :class:`UnexpectedError`（review #22/M19：内部不变量错误）。
"""

from typing import Any, Callable, Optional

import torch

from msmodelslim.utils.exception import UnexpectedError

from .storage_tier import StorageTier, _is_torch_tensor


class DeviceStorage(StorageTier):
    """片上内存后端，仅存 NPU ``torch.Tensor``。

    张量经 ``.to(device)`` 迁移至目标设备后以引用持有；记账 ``tensor.nbytes``。
    非张量数据写入将抛出 :class:`UnexpectedError`（内部不变量错误，review #22/M19）。

    绑卡支持惰性解析（review #43）：传入 ``device_resolver`` 后 ``device``
    每次访问现解析——分布式子进程反序列化早于 ``init_process_group``，
    卡号只有等分布式就绪后才可能正确解析，每次现算使绑定对时序免疫。
    """

    supports_tensor = True
    supports_non_tensor = False

    def __init__(
        self,
        capacity_limit: int,
        device: str = "npu:0",
        device_resolver: Optional[Callable[[], str]] = None,
    ):
        super().__init__("device", capacity_limit)
        self._device = device
        self._device_resolver = device_resolver
        self._store: dict = {}
        self._sizes: dict = {}
        self._used: int = 0

    @property
    def device(self) -> str:
        """绑定的设备号：有 resolver 时每次访问现解析，否则返回构造时的固定值。"""
        if self._device_resolver is not None:
            return self._device_resolver()
        return self._device

    def put(self, key: str, value: Any) -> int:
        if not _is_torch_tensor(value):
            raise UnexpectedError(
                "DeviceStorage only accepts torch.Tensor, got %s." % type(value).__name__,
                action="Internal invariant violation: select_tier should prevent non-tensor from reaching device tier.",
            )
        tensor = value
        if str(tensor.device) != self.device:
            tensor = tensor.to(self.device)
        size = tensor.nbytes
        if key in self._sizes:
            self._used -= self._sizes[key]
        self._store[key] = tensor
        self._sizes[key] = size
        self._used += size
        return size

    def get(self, key: str) -> torch.Tensor:
        if key not in self._store:
            raise KeyError(key)
        return self._store[key]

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

    def probe(self, size: int) -> bool:
        """物理 HBM 探测：设备剩余 HBM 是否 >= size。

        用于读时提升失败的冷却判断（容量记账为软上限，不与模型权重抢占判断，
        记账充足但物理 HBM 不足时 put 的 .to(device) 会 OOM）。
        探测自身异常按不足保守处理，避免绕过冷却。

        非 NPU device（如 cpu）无 HBM OOM 风险，直接视为充足（True）——
        不触碰 torch.npu API：CPU device 下调用 mem_get_info 会触发 NPU
        惰性初始化（纯 CPU 场景被隐式绑卡，且 forked 隔离用例因此互相污染）。
        """
        if not str(self.device).startswith("npu"):
            return True
        try:
            index = int(self.device.split(":")[-1])
            free, _total = torch.npu.mem_get_info(index)
            return free >= size
        except Exception:  # pylint: disable=broad-except
            return False
