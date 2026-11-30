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

file_keyed_persistence
======================

按键持久化的文件系统实现（基础设施适配，review #41）。

响应 adaptive_context 磁盘层的"按键持久化"诉求协议（KeyedPersistence）：
- key → 文件名映射：``<root_dir>/<sha1(key)><ext>``（张量 ``.safetensors``、
  字节载荷 ``.pkl``，与既有磁盘缓存布局一致，旧缓存兼容）；
- 张量经 safetensors 落盘，字节载荷原样写 ``.pkl``；
- 读取字节载荷前校验属主与大小上限（安全边界）；
- 容量记账所需的"真实落盘字节数"由 save 返回值提供。

依赖方向：infra → core 单向（本模块 import core 协议，core 不感知本模块）；
实例由组合根（CLI）构造并注入领域层。
"""

import hashlib
import os
import shutil
import uuid
from typing import Optional

import torch
from safetensors.torch import load_file, save_file

from msmodelslim.core.context.adaptive_context.storage_tier.persistence import (
    KeyedPersistence,
)
from msmodelslim.utils.exception import SecurityError
from msmodelslim.utils.logging import logger_setter

_TENSOR_EXT = ".safetensors"

# 属主校验仅在 POSIX 平台可用（review #48）：Windows 等 非 POSIX 平台的 os
# 无 getuid 属性，属主概念本身不存在——该平台上跳过属主比对（篡改防护退化为
# 大小上限 + 目录 ACL），避免 load_bytes 抛 AttributeError。import 时求值一次。
_HAS_GETUID = hasattr(os, "getuid")
_BYTES_EXT = ".pkl"

# 缓存 pickle 文件最大允许大小（防恶意超大文件耗尽内存）
_MAX_PICKLE_SIZE = 512 * 1024 * 1024  # 512MB


@logger_setter("msmodelslim.infra.file_keyed_persistence")
class FileKeyedPersistence(KeyedPersistence):
    """按键持久化的文件系统实现。

    仅持有 ``root_dir`` 字符串字段，可 pickle（分布式 mp.spawn 下发兼容）。
    """

    def __init__(self, root_dir: str):
        self.root_dir = root_dir
        os.makedirs(root_dir, exist_ok=True)

    def _path(self, key: str, ext: str) -> str:
        digest = hashlib.sha1(key.encode("utf-8"), usedforsecurity=False).hexdigest()
        return os.path.join(self.root_dir, digest + ext)

    # ---- 张量载荷（safetensors）----

    def save_tensor(self, key: str, tensor: torch.Tensor) -> int:
        path = self._path(key, _TENSOR_EXT)
        save_file({"value": tensor.contiguous()}, path)
        return os.path.getsize(path)

    def load_tensor(self, key: str) -> torch.Tensor:
        path = self._path(key, _TENSOR_EXT)
        if not os.path.exists(path):
            raise KeyError(key)
        return load_file(path)["value"]

    def delete_tensor(self, key: str) -> None:
        path = self._path(key, _TENSOR_EXT)
        if os.path.exists(path):
            os.remove(path)

    def exists_tensor(self, key: str) -> bool:
        return os.path.exists(self._path(key, _TENSOR_EXT))

    # ---- 字节载荷（pickle 文件）----

    def save_bytes(self, key: str, data: bytes) -> int:
        path = self._path(key, _BYTES_EXT)
        with open(path, "wb") as fp:
            fp.write(data)
        return os.path.getsize(path)

    def load_bytes(self, key: str) -> bytes:
        path = self._path(key, _BYTES_EXT)
        if not os.path.exists(path):
            raise KeyError(key)
        stat_info = os.stat(path)
        if _HAS_GETUID and stat_info.st_uid != os.getuid():
            raise SecurityError(
                "Disk cache file owner mismatch: %s (uid=%d, expected %d)." % (path, stat_info.st_uid, os.getuid()),
                action="Cache file may have been tampered; remove and regenerate.",
            )
        if stat_info.st_size > _MAX_PICKLE_SIZE:
            raise SecurityError(
                "Disk cache file too large: %s (%d bytes, max %d)." % (path, stat_info.st_size, _MAX_PICKLE_SIZE),
                action="Cache file may have been tampered; remove and regenerate.",
            )
        with open(path, "rb") as fp:
            return fp.read()  # nosec B301 - 已校验属主和大小

    def delete_bytes(self, key: str) -> None:
        path = self._path(key, _BYTES_EXT)
        if os.path.exists(path):
            os.remove(path)

    def exists_bytes(self, key: str) -> bool:
        return os.path.exists(self._path(key, _BYTES_EXT))


def create_run_scoped_persistence(base_dir: str, run_id: Optional[str] = None) -> FileKeyedPersistence:
    """按运行隔离创建按键持久化：本运行专属目录为 ``<base_dir>/<run_id>/``。

    磁盘缓存目录生命周期（review #47）：base_dir 由调用方保证为缓存专有目录
    （如 ``<save_path>/.adaptive_context_cache``，勿混放其它数据）。构造时清理
    base_dir 下非当前 run_id 的陈旧条目（上一轮残留 + 旧扁平布局文件）——
    磁盘缓存键含每轮随机的 store_id，陈旧文件跨运行不可达、纯属垃圾，
    清理零数据损失。

    多卡并发安全：同一运行的各 rank 须共享同一 run_id（父进程生成后经
    pickle 下发或参数传递）——各 rank 只清理"非本运行"的条目，不会互删
    同运行其他 rank 正在写入的内容。

    Args:
        base_dir: 缓存专有根目录（由本函数托管其内容）。
        run_id: 本运行的隔离目录名；缺省自动生成。同运行多进程必须显式传同一值。

    Returns:
        FileKeyedPersistence: root_dir 指向运行专属子目录（可 pickle 下发）。
    """
    run_id = run_id or uuid.uuid4().hex
    os.makedirs(base_dir, exist_ok=True)
    for entry in os.listdir(base_dir):
        if entry == run_id:
            continue
        stale = os.path.join(base_dir, entry)
        if os.path.isdir(stale):
            shutil.rmtree(stale, ignore_errors=True)
        else:
            try:
                os.remove(stale)
            except OSError:
                pass
    return FileKeyedPersistence(root_dir=os.path.join(base_dir, run_id))
