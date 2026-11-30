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

adaptive_context.storage_tier.persistence
=========================================

磁盘层持久化诉求协议（review #41）。

按《msModelSlim 架构》基础设施层约定，领域层显式提出"按键持久化张量与
字节载荷"的诉求并归纳为本协议；文件系统实现（文件名映射、safetensors/
pickle 落盘、属主与大小校验）由 ``msmodelslim.infra`` 基础设施适配提供，
经组合根（CLI）注入，领域层不做任何文件系统操作。
"""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


class KeyedPersistence(ABC):
    """按键持久化诉求协议：按 key 存取张量与字节载荷。

    - 张量载荷由实现方负责持久化格式（如 safetensors）；
    - 字节载荷由实现方原样落盘（领域层已完成序列化）；
    - ``save`` 返回真实落盘字节数，供领域层容量记账；
    - 同一 key 的张量与字节载荷相互独立，可分别存在。
    """

    @abstractmethod
    def save_tensor(self, key: str, tensor: "torch.Tensor") -> int:
        """持久化张量，返回落盘字节数。"""

    @abstractmethod
    def load_tensor(self, key: str) -> "torch.Tensor":
        """读取张量。key 不存在时抛 KeyError。"""

    @abstractmethod
    def save_bytes(self, key: str, data: bytes) -> int:
        """原样持久化字节载荷，返回落盘字节数。"""

    @abstractmethod
    def load_bytes(self, key: str) -> bytes:
        """读取字节载荷。key 不存在时抛 KeyError。"""

    @abstractmethod
    def delete_tensor(self, key: str) -> None:
        """删除张量载荷；不存在时静默（幂等）。"""

    @abstractmethod
    def delete_bytes(self, key: str) -> None:
        """删除字节载荷；不存在时静默（幂等）。"""

    @abstractmethod
    def exists_tensor(self, key: str) -> bool:
        """张量载荷是否存在。"""

    @abstractmethod
    def exists_bytes(self, key: str) -> bool:
        """字节载荷是否存在。"""
