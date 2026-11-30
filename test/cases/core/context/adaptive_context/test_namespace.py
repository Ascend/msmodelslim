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

test_namespace
==============

AdaptiveNamespace 镜像用例（review #59 逐文件镜像口径）：经
AdaptiveLocalContext 公开路径验证 namespace 的创建幂等、隔离性与
state/debug 双存储独立性。
"""

import torch

from msmodelslim.core.context.adaptive_context.config_loader import AdaptiveConfig
from msmodelslim.core.context.adaptive_context.context import AdaptiveLocalContext
from msmodelslim.infra.file_keyed_persistence import FileKeyedPersistence


def _make_ctx(tmp_disk_dir, enable_debug=False):
    cfg = AdaptiveConfig(
        device_capacity_limit=1024 * 1024,
        memory_capacity_limit=4 * 1024 * 1024,
        disk_capacity_limit=8 * 1024 * 1024,
        disk_cache_dir=str(tmp_disk_dir),
    )
    return AdaptiveLocalContext(
        enable_debug=enable_debug,
        config=cfg,
        save_path=str(tmp_disk_dir),
        disk_persistence=FileKeyedPersistence(root_dir=str(tmp_disk_dir)),
        device="cpu",
    )


class TestAdaptiveNamespace:
    def test_same_key_returns_same_namespace_instance(self, tmp_disk_dir):
        """场景：同 key 两次访问。预期：返回同一 namespace 实例（创建幂等）。"""
        ctx = _make_ctx(tmp_disk_dir)
        first = ctx["layer_0"]
        second = ctx["layer_0"]
        assert first is second

    def test_different_keys_are_isolated_namespaces(self, tmp_disk_dir):
        """场景：不同 key。预期：不同实例，state 互不可见。"""
        ctx = _make_ctx(tmp_disk_dir)
        ns_a = ctx["A"]
        ns_b = ctx["B"]
        assert ns_a is not ns_b
        ns_a.state["x"] = 1
        assert "x" not in ns_b.state

    def test_state_and_debug_are_independent_stores(self, tmp_disk_dir):
        """场景：enable_debug 下 state 与 debug 分别写入。预期：互不影响。"""
        ctx = _make_ctx(tmp_disk_dir, enable_debug=True)
        ns = ctx["l"]
        ns.state["act"] = torch.randn(4, 4)
        ns.debug["meta"] = "m"
        assert "meta" not in ns.state
        assert "act" not in ns.debug
        assert ns.debug["meta"] == "m"

    def test_namespace_not_created_before_first_access(self, tmp_disk_dir):
        """场景：未访问的 key。预期：不在内部命名空间表中（懒创建）。"""
        ctx = _make_ctx(tmp_disk_dir)
        assert "lazy" not in ctx._namespaces
        _ = ctx["lazy"]
        assert "lazy" in ctx._namespaces
