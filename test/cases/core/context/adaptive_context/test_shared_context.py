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

test_shared_context
===================

AdaptiveSharedContext（分布式）镜像用例（review #59 逐文件镜像口径，自
test_manager.py 迁移）。

.. note::

    本文件涉及 fork server 子进程，与 NPU 运行时存在 fork 冲突（NPU 初始化后
    fork 会报 "Cannot re-initialize NPU in forked subprocess"）。2 个 NPU 用例
    已加 ``@pytest.mark.forked``（NPU 初始化隔离到子进程，不污染主进程，
    review #54），文件内任意顺序可跑；跨文件乱序（其它 NPU 文件先行）仍会
    触发 autouse fixture 兜底 skip。

    真实多卡端到端验证需 NPU 环境 + ``msmodelslim quant --device npu:0,1,2,3``。
    详见设计文档第 9 章"设计约束"。
"""

import sys

import pytest
import torch

from msmodelslim.core.context.adaptive_context.config_loader import AdaptiveConfig
from msmodelslim.core.context.adaptive_context.shared_context import AdaptiveSharedContext
from msmodelslim.utils.exception import ContextCapacityError
from msmodelslim.infra.file_keyed_persistence import FileKeyedPersistence

linux_required = pytest.mark.skipif(sys.platform != "linux", reason="requires Linux SO_PEERCRED")

# 张量写入 device 层需 NPU（.to(npu)）；CPU-only torch（CI）环境下跳过
try:
    import torch_npu  # noqa: F401

    _HAS_NPU = torch.npu.is_available()
except Exception:  # pylint: disable=broad-except
    _HAS_NPU = False
npu_required = pytest.mark.skipif(not _HAS_NPU, reason="requires Ascend NPU")


def _npu_initialized() -> bool:
    """检测 NPU 是否已在当前进程初始化（fork 前置条件检查）。"""
    try:
        if hasattr(torch, "npu") and torch.npu.is_available():
            return bool(torch.npu.is_initialized())
    except Exception:  # pylint: disable=broad-except
        return False
    return False


def _cfg(tmp_disk_dir, **kw):
    base = dict(
        device_capacity_limit=2 * 1024 * 1024,
        memory_capacity_limit=4 * 1024 * 1024,
        disk_capacity_limit=20 * 1024 * 1024,
        disk_cache_dir=tmp_disk_dir,
        state_promote_on_read=True,
    )
    base.update(kw)
    return AdaptiveConfig(**base)


@linux_required
class TestAdaptiveSharedContext:
    """分布式上下文测试。

    AdaptiveManager 复用 PeercredManager 的 fork-based 子进程。**顺序契约**：
    NPU 初始化必须发生在 fork server **之后**——先 init NPU 再 fork，
    fork 出的子树继承已初始化的 NPU 运行时，后续任何 NPU 调用都会抛
    "Cannot re-initialize NPU in forked subprocess"。

    因此两个 NPU 用例（``@pytest.mark.forked`` + ``npu_required``）**置于本类
    最前**：各自在独立 fork 子进程内首次 init NPU（合法），不污染主进程；
    同会话后续用例（含跨文件）只要在这些用例**之前**没有其它 NPU init 即可。
    跨文件乱序（其它 NPU 文件先行）由 autouse fixture 兜底 skip。
    """

    @pytest.fixture(autouse=True)
    def _skip_if_npu_initialized(self):
        if _npu_initialized():
            pytest.skip(
                "NPU already initialized in this process; fork-based AdaptiveManager "
                "cannot start. Run this file in isolation to exercise distributed paths."
            )

    # --- fork 用例置顶（顺序契约：先 fork server，后 init NPU）---

    @pytest.mark.forked
    @npu_required
    def test_state_roundtrips_tensor_when_write_read(self, tmp_disk_dir):
        """场景：经 proxy 写读张量。预期：值一致。

        注：CPU 张量写入 device 层时会被迁移上卡（DeviceStorage.put 的 .to(npu)，
        属设计行为），读回为 NPU 张量；断言比较值而非设备。
        NPU 首次 init 发生在本 fork 子进程内（主进程干净），合法。
        """
        ctx = AdaptiveSharedContext(
            config=_cfg(tmp_disk_dir),
            save_path=tmp_disk_dir,
            disk_persistence=FileKeyedPersistence(root_dir=tmp_disk_dir),
        )
        try:
            ns = ctx["l"]
            t = torch.randn(20, 20, dtype=torch.float32)
            ns.state["t"] = t
            back = ns.state["t"]
            assert torch.equal(back.cpu(), t)
        finally:
            ctx.shutdown()

    @pytest.mark.forked
    @npu_required
    def test_namespaces_share_capacity_when_multi_namespace(self, tmp_disk_dir):
        """场景：多 namespace 经 proxy 共享 server 侧容量。预期：全局协调。

        同上：NPU init 发生在本 fork 子进程内（每次 forked 都是全新复制），
        合法；若主进程已被其它 NPU 用例污染则由 autouse fixture 兜底 skip。
        """
        ctx = AdaptiveSharedContext(
            config=_cfg(tmp_disk_dir, device_capacity_limit=200 * 1024, memory_capacity_limit=4 * 1024 * 1024),
            save_path=tmp_disk_dir,
            disk_persistence=FileKeyedPersistence(root_dir=tmp_disk_dir),
        )
        try:
            big = torch.randn(200, 200, dtype=torch.float32)
            x = torch.randn(100, 100, dtype=torch.float32)
            ctx["A"].state["big"] = big  # 160KB
            ctx["B"].state["x"] = x  # 40KB
            # device 200KB 被 A 占 160KB，B 的 40KB 还能放下，但边界紧
            # 主要验证不崩溃、值一致（读回张量在 npu 上，比较需转 cpu）
            assert torch.equal(ctx["A"].state["big"].cpu(), big)
            assert torch.equal(ctx["B"].state["x"].cpu(), x)
        finally:
            ctx.shutdown()

    # --- 非 NPU 用例（不 init NPU，不影响 fork 前置条件）---

    def test_result_zone_publishes_and_fetches_when_attached(self, tmp_disk_dir):
        """场景（#62）：结果区装配后发布/拉取分析载荷。预期：available 且原样往返。

        低频结果区经 validated_dict 容器（server 端持锁），载荷为 KB 级纯
        Python 数据（经 blake2b 校验）；激活数据面不受影响（仍本地三级缓存）。
        """
        ctx = AdaptiveSharedContext(
            config=_cfg(tmp_disk_dir),
            save_path=tmp_disk_dir,
            disk_persistence=FileKeyedPersistence(root_dir=tmp_disk_dir),
        )
        try:
            zone = ctx.result_zone
            assert zone.available is True
            payload = {"layer_scores": [{"name": "l0", "score": 1.0}], "method": "std"}
            zone.publish(rank=0, payload=payload)
            assert zone.fetch(rank=0) == payload
            assert zone.fetch_all() == {0: payload}
            assert zone.fetch(rank=1) is None
        finally:
            ctx.shutdown()

    def test_state_roundtrips_non_tensor_when_write_read(self, tmp_disk_dir):
        """场景：经 proxy 写读非张量。预期：值一致。"""
        ctx = AdaptiveSharedContext(
            config=_cfg(tmp_disk_dir),
            save_path=tmp_disk_dir,
            disk_persistence=FileKeyedPersistence(root_dir=tmp_disk_dir),
        )
        try:
            ns = ctx["l"]
            ns.state["meta"] = {"k": [1, 2, 3]}
            assert ns.state["meta"] == {"k": [1, 2, 3]}
        finally:
            ctx.shutdown()

    def test_state_reports_len_contains_when_populated(self, tmp_disk_dir):
        """场景：经 proxy 调用 len/contains/keys。预期：返回正确结果。"""
        ctx = AdaptiveSharedContext(
            config=_cfg(tmp_disk_dir),
            save_path=tmp_disk_dir,
            disk_persistence=FileKeyedPersistence(root_dir=tmp_disk_dir),
        )
        try:
            ns = ctx["l"]
            ns.state["a"] = 1
            ns.state["b"] = 2
            assert len(ns.state) == 2
            assert "a" in ns.state
            assert set(ns.state.keys()) == {"a", "b"}
        finally:
            ctx.shutdown()

    def test_state_removes_key_when_deleted(self, tmp_disk_dir):
        """场景：经 proxy 删除键。预期：contains 变 False。"""
        ctx = AdaptiveSharedContext(
            config=_cfg(tmp_disk_dir),
            save_path=tmp_disk_dir,
            disk_persistence=FileKeyedPersistence(root_dir=tmp_disk_dir),
        )
        try:
            ns = ctx["l"]
            ns.state["k"] = 1
            del ns.state["k"]
            assert "k" not in ns.state
        finally:
            ctx.shutdown()

    def test_state_raises_capacity_error_when_tiers_exhausted(self, tmp_disk_dir):
        """场景：经 proxy 写入超容量数据。预期：抛 ContextCapacityError。"""
        ctx = AdaptiveSharedContext(
            config=_cfg(tmp_disk_dir, device_capacity_limit=0, memory_capacity_limit=0, disk_capacity_limit=0),
            save_path=tmp_disk_dir,
            disk_persistence=FileKeyedPersistence(root_dir=tmp_disk_dir),
        )
        try:
            ns = ctx["l"]
            try:
                ns.state["huge"] = torch.randn(100, 100, dtype=torch.float32)
                raise AssertionError("should have raised ContextCapacityError")
            except ContextCapacityError as e:
                assert e.code == 205
        finally:
            ctx.shutdown()
