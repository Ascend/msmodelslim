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

test_device_storage
===================

DeviceStorage 镜像用例（review #59 逐文件镜像口径，自 test_storage_tier.py
拆出）：put/get 往返、NPU 迁移、非张量拒绝、记账、惰性绑卡（#43）。
"""

import pytest
import torch

from msmodelslim.core.context.adaptive_context.storage_tier.device_storage import DeviceStorage
from msmodelslim.utils.exception import UnexpectedError

try:
    import torch_npu  # noqa: F401

    _HAS_NPU = torch.npu.is_available()
except Exception:  # pylint: disable=broad-except
    _HAS_NPU = False

npu_required = pytest.mark.skipif(not _HAS_NPU, reason="requires Ascend NPU")


class TestDeviceStorage:
    @npu_required
    @pytest.mark.forked
    def test_put_get_roundtrips_tensor_when_npu_tensor(self):
        """场景：存取 NPU 张量。预期：返回张量在 npu 设备且数值一致。"""
        store = DeviceStorage(capacity_limit=10 * 1024 * 1024, device="npu:0")
        t = torch.randn(10, 10, dtype=torch.float32)
        size = store.put("k", t)
        assert size == t.nbytes
        back = store.get("k")
        assert back.device.type == "npu"
        assert torch.equal(back.cpu(), t)

    @npu_required
    @pytest.mark.forked
    def test_put_migrates_tensor_to_npu_when_cpu_tensor(self):
        """场景：存入 CPU 张量。预期：自动迁移到 npu。"""
        store = DeviceStorage(capacity_limit=10 * 1024 * 1024, device="npu:0")
        t = torch.randn(5, 5, dtype=torch.float32)
        store.put("k", t)
        assert store.get("k").device.type == "npu"

    def test_put_raises_unexpected_error_when_non_tensor(self):
        """场景：存入非张量。预期：抛 UnexpectedError（review #22/M19：内部不变量错误，非用户输入错误）。"""
        store = DeviceStorage(capacity_limit=10 * 1024 * 1024, device="npu:0")
        with pytest.raises(UnexpectedError):
            store.put("k", {"a": 1})

    def test_delete_releases_used_size_when_key_exists(self):
        """场景：删除张量。预期：used 归零。"""
        store = DeviceStorage(capacity_limit=10 * 1024 * 1024, device="cpu")
        t = torch.randn(10, 10, dtype=torch.float32)
        store.put("k", t)
        assert store.used() == t.nbytes
        released = store.delete("k")
        assert released == t.nbytes
        assert store.used() == 0

    def test_get_raises_key_error_when_key_missing(self):
        """场景：读取不存在的键。预期：抛 KeyError。"""
        store = DeviceStorage(capacity_limit=1024, device="cpu")
        with pytest.raises(KeyError):
            store.get("missing")

    def test_remaining_clamps_to_zero_when_overused(self):
        """场景：used 超过上限。预期：remaining 不为负。"""
        store = DeviceStorage(capacity_limit=100, device="cpu")
        assert store.remaining() == 100


class TestDeviceStorageLazyBinding:
    """review #43：device 层惰性绑卡——反序列化早于 init_process_group 的时序免疫。"""

    def test_device_resolves_lazily_via_resolver(self):
        """场景：传 resolver，其返回值随分布式状态变化。预期：device 每次访问现解析。"""
        resolved = {"device": "npu:0"}  # 模拟 dist 未就绪时的兜底解析
        store = DeviceStorage(capacity_limit=1024, device_resolver=lambda: resolved["device"])
        assert store.device == "npu:0"  # dist 未就绪：兜底
        resolved["device"] = "npu:2"  # 模拟 init_process_group 完成 → device_indices[rank]
        assert store.device == "npu:2"  # 就绪后解析到实际卡号

    def test_device_falls_back_to_fixed_string_without_resolver(self):
        """场景：不传 resolver（单进程路径）。预期：行为与原固定字符串一致。"""
        store = DeviceStorage(capacity_limit=1024, device="npu:3")
        assert store.device == "npu:3"


class TestDeviceStorageProbe:
    """probe 物理 HBM 探测（读时提升失败分类用）。"""

    def test_probe_returns_true_when_device_is_cpu_without_touching_npu(self):
        """场景：CPU device。预期：直接视为充足（True），不触碰 torch.npu API。

        回归覆盖（#62 验证期发现）：CPU device 下调用 torch.npu.mem_get_info
        会触发 NPU 惰性初始化——纯 CPU 场景被隐式绑卡，且同会话 forked NPU
        用例因主进程已 init 而互相污染（"Cannot re-initialize NPU"）。
        """
        store = DeviceStorage(capacity_limit=180 * 1024, device="cpu")
        assert store.probe(size=40 * 1024) is True

    @npu_required
    @pytest.mark.forked
    def test_probe_compares_free_hbm_when_npu_device(self):
        """场景：NPU device。预期：按剩余 HBM 与 size 比较（真实探测）。"""
        store = DeviceStorage(capacity_limit=10 * 1024 * 1024, device="npu:0")
        assert store.probe(size=4) is True  # 4 字节 << 任意真实卡剩余
        assert store.probe(size=1 << 62) is False  # 不可满足的巨大请求

    @pytest.mark.forked
    def test_probe_returns_false_when_npu_probe_raises(self, monkeypatch):
        """场景：NPU device 探测自身异常。预期：按不足保守处理（False）。"""
        store = DeviceStorage(capacity_limit=1024, device="npu:0")

        class _FakeNpu:
            @staticmethod
            def mem_get_info(index):
                raise RuntimeError("mock probe failure")

        monkeypatch.setattr(torch, "npu", _FakeNpu, raising=False)
        assert store.probe(size=4) is False
