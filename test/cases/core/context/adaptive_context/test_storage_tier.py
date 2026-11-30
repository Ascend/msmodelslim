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

test_storage_tier
=================

StorageTier 抽象基类契约镜像用例（review #59 逐文件镜像口径）。

各后端的具体行为已拆分至同目录镜像文件：
- test_device_storage.py（DeviceStorage，含 #43 惰性绑卡）
- test_memory_storage.py（MemoryStorage）
- test_disk_storage.py（DiskStorage，含 #47 判据统一）
"""

import pytest

from msmodelslim.core.context.adaptive_context.storage_tier import StorageTier


class _MinimalTier(StorageTier):
    """最小可用子类：仅实现抽象方法，用于验证基类提供的默认行为。"""

    def __init__(self, capacity_limit=1024):
        super().__init__("minimal", capacity_limit)
        self._store = {}

    def put(self, key, value):
        self._store[key] = value
        return 8

    def get(self, key):
        return self._store[key]

    def delete(self, key):
        del self._store[key]
        return 8

    def contains(self, key):
        return key in self._store

    def used(self):
        return 8 * len(self._store)


class TestStorageTierContract:
    def test_base_class_cannot_be_instantiated(self):
        """场景：直接实例化抽象基类。预期：抛 TypeError。"""
        with pytest.raises(TypeError):
            StorageTier("minimal", 1024)  # pylint: disable=abstract-class-instantiated  # 用例即验证抽象性

    def test_minimal_subclass_satisfies_contract(self):
        """场景：实现全部抽象方法的最小子类。预期：可实例化且基本读写可用。"""
        tier = _MinimalTier()
        tier.put("k", "v")
        assert tier.contains("k")
        assert tier.get("k") == "v"
        tier.delete("k")
        assert not tier.contains("k")

    def test_remaining_derives_from_capacity_and_used(self):
        """场景：子类记账后。预期：remaining = capacity - used，不为负。"""
        tier = _MinimalTier(capacity_limit=24)
        assert tier.remaining() == 24
        tier.put("a", "x")
        tier.put("b", "y")
        assert tier.remaining() == 24 - 16

    def test_tier_metadata_exposed(self):
        """场景：构造参数。预期：tier_name/capacity_limit 正确暴露。"""
        tier = _MinimalTier(capacity_limit=512)
        assert tier.tier_name == "minimal"
        assert tier.capacity_limit == 512

    def test_probe_defaults_true_when_unimplemented(self):
        """场景：未覆写 probe 的子类调用 probe。

        预期：基类默认 True（内存层 dict 赋值不因容量失败，OOM 由系统
        killer 处理）；device 层覆写为物理 HBM 探测。
        """
        tier = _MinimalTier()
        assert tier.probe(1024) is True
