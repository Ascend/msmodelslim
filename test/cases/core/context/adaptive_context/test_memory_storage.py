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

test_memory_storage
===================

MemoryStorage 镜像用例（review #59 逐文件镜像口径，自 test_storage_tier.py
拆出）：混合存取记账、NPU 张量转 CPU、删除销账。
"""

import pytest
import torch

from msmodelslim.core.context.adaptive_context.storage_tier.memory_storage import MemoryStorage

try:
    import torch_npu  # noqa: F401

    _HAS_NPU = torch.npu.is_available()
except Exception:  # pylint: disable=broad-except
    _HAS_NPU = False

npu_required = pytest.mark.skipif(not _HAS_NPU, reason="requires Ascend NPU")


class TestMemoryStorage:
    def test_put_get_roundtrips_when_tensor_and_non_tensor(self):
        """场景：混合存取张量与非张量。预期：记账正确、值一致。"""
        store = MemoryStorage(capacity_limit=10 * 1024 * 1024)
        t = torch.randn(8, 8, dtype=torch.float32)
        store.put("t", t)
        store.put("d", {"x": 1})
        assert torch.equal(store.get("t"), t)
        assert store.get("d") == {"x": 1}
        assert store.used() == t.nbytes + len(__import__("pickle").dumps({"x": 1}))

    @npu_required
    @pytest.mark.forked
    def test_put_converts_tensor_to_cpu_when_npu_tensor(self):
        """场景：存入 NPU 张量。预期：自动转 CPU。"""
        store = MemoryStorage(capacity_limit=10 * 1024 * 1024)
        t = torch.randn(4, 4, dtype=torch.float32).npu()
        store.put("k", t)
        assert store.get("k").device.type == "cpu"

    def test_delete_releases_used_size_when_key_exists(self):
        """场景：删除键。预期：used 减少。"""
        store = MemoryStorage(capacity_limit=10 * 1024 * 1024)
        store.put("k", "hello")
        store.delete("k")
        assert store.used() == 0
        assert not store.contains("k")
