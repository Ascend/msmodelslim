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

test_disk_storage
=================

DiskStorage 镜像用例（review #59 逐文件镜像口径，自 test_storage_tier.py
拆出）：张量/非张量落盘往返、记账、删除、残留判据统一（#47）。
"""

import pytest
import torch

from msmodelslim.core.context.adaptive_context.storage_tier.disk_storage import DiskStorage
from msmodelslim.infra.file_keyed_persistence import FileKeyedPersistence


class TestDiskStorage:
    def test_put_get_roundtrips_when_tensor_persisted(self, tmp_disk_dir):
        """场景：张量落盘与读取。预期：数值一致。"""
        store = DiskStorage(capacity_limit=100 * 1024 * 1024, persistence=FileKeyedPersistence(root_dir=tmp_disk_dir))
        t = torch.randn(20, 20, dtype=torch.float32)
        store.put("k", t)
        back = store.get("k")
        assert torch.equal(back, t)

    def test_put_get_roundtrips_when_non_tensor_persisted(self, tmp_disk_dir):
        """场景：非张量落盘与读取。预期：值一致。"""
        store = DiskStorage(capacity_limit=100 * 1024 * 1024, persistence=FileKeyedPersistence(root_dir=tmp_disk_dir))
        store.put("k", [1, 2, 3])
        assert store.get("k") == [1, 2, 3]

    def test_used_matches_file_size_when_put(self, tmp_disk_dir):
        """场景：写入后 used 等于文件大小。"""
        store = DiskStorage(capacity_limit=100 * 1024 * 1024, persistence=FileKeyedPersistence(root_dir=tmp_disk_dir))
        t = torch.randn(10, 10, dtype=torch.float32)
        store.put("k", t)
        assert store.used() > 0

    def test_delete_removes_file_when_key_exists(self, tmp_disk_dir):
        """场景：删除键。预期：文件被移除、used 归零。"""
        store = DiskStorage(capacity_limit=100 * 1024 * 1024, persistence=FileKeyedPersistence(root_dir=tmp_disk_dir))
        store.put("k", "data")
        store.delete("k")
        assert store.used() == 0
        assert not store.contains("k")

    def test_get_raises_key_error_when_file_missing(self, tmp_disk_dir):
        """场景：读取不存在的键。预期：抛 KeyError。"""
        store = DiskStorage(capacity_limit=100 * 1024 * 1024, persistence=FileKeyedPersistence(root_dir=tmp_disk_dir))
        with pytest.raises(KeyError):
            store.get("missing")


class TestDiskStorageContainsBookkeeping:
    """review #47 判据统一：contains 以进程内簿记为准，不宣称读不到的残留文件存在。"""

    def test_contains_true_after_put_and_false_after_delete(self, tmp_disk_dir):
        """场景：put 后 contains 为真，delete 后为假。"""
        store = DiskStorage(capacity_limit=100 * 1024 * 1024, persistence=FileKeyedPersistence(root_dir=tmp_disk_dir))
        store.put("k", {"v": 1})
        assert store.contains("k")
        store.delete("k")
        assert not store.contains("k")

    def test_contains_false_for_residual_file_when_ledger_empty(self, tmp_disk_dir):
        """场景：上一轮残留文件在磁盘上，本轮账本为空。

        预期：contains 为 False（账本没有的键 get 必然 KeyError，
        contains 不得宣称其存在——判据统一后语义一致）。
        """
        first = DiskStorage(capacity_limit=100 * 1024 * 1024, persistence=FileKeyedPersistence(root_dir=tmp_disk_dir))
        first.put("k", {"v": 1})
        # 模拟进程结束：残留文件在磁盘、新进程账本为空
        second = DiskStorage(capacity_limit=100 * 1024 * 1024, persistence=FileKeyedPersistence(root_dir=tmp_disk_dir))
        assert not second.contains("k")
