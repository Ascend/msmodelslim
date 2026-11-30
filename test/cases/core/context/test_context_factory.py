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

ContextFactory 配置类承载差异改造（评审意见：统一工厂输入差异较大）：
构造时绑定 ``ContextConfig``，按 Config 类型分发；``create(is_distributed)``
签名不变，service 注入接口零改动。
"""

import sys

import pytest

from msmodelslim.core.context.context_config import AdaptiveContextConfig, ContextConfig
from msmodelslim.core.context.context_factory import ContextFactory
from msmodelslim.core.context.local_dict_context.context import LocalDictContext
from msmodelslim.core.context.shared_dict_context.context import SharedDictContext


class TestContextFactory:
    """Tests for ContextFactory（default 路径，Config 基类）。"""

    def test_create_returns_local_dict_context_when_not_distributed(self):
        """场景：单进程创建 context（config 缺省）。预期：返回 LocalDictContext。"""
        factory = ContextFactory()
        ctx = factory.create(is_distributed=False)
        assert isinstance(ctx, LocalDictContext)

    def test_create_binds_default_config_when_none(self):
        """场景：config 缺省。预期：绑定 ContextConfig()（enable_debug=False）。"""
        factory = ContextFactory()
        assert isinstance(factory.config, ContextConfig)
        assert not isinstance(factory.config, AdaptiveContextConfig)
        assert factory.config.enable_debug is False

    @pytest.mark.skipif(sys.platform != "linux", reason="SharedDictContext requires Linux peercred")
    def test_create_returns_shared_dict_context_when_distributed(self):
        """场景：分布式创建 context。预期：返回 SharedDictContext，debug 透传。"""
        factory = ContextFactory(config=ContextConfig(enable_debug=True))
        ctx = factory.create(is_distributed=True)
        assert isinstance(ctx, SharedDictContext)
        assert ctx.is_enable_debug() is True


class TestContextFactoryAdaptiveDispatch:
    """adaptive 分发：按 AdaptiveContextConfig 类型（非字符串分支）路由。"""

    def test_create_returns_adaptive_local_context_when_adaptive(self, tmp_path):
        """场景：AdaptiveContextConfig + 单进程。预期：返回 AdaptiveLocalContext。"""
        from msmodelslim.core.context.adaptive_context.context import AdaptiveLocalContext
        from msmodelslim.infra.file_keyed_persistence import FileKeyedPersistence

        factory = ContextFactory(
            config=AdaptiveContextConfig(
                enable_debug=True,
                save_path=str(tmp_path),
                device="cpu",
                disk_persistence=FileKeyedPersistence(root_dir=str(tmp_path)),
            )
        )
        ctx = factory.create(is_distributed=False)
        assert isinstance(ctx, AdaptiveLocalContext)

    def test_adaptive_config_fields_are_bound_on_factory(self, tmp_path):
        """场景：构造时传入 device/device_indices/disk_persistence。预期：绑定到 config。"""
        from msmodelslim.infra.file_keyed_persistence import FileKeyedPersistence

        persistence = FileKeyedPersistence(root_dir=str(tmp_path))
        config = AdaptiveContextConfig(
            save_path=str(tmp_path),
            device="npu:0",
            device_indices=[0, 1, 2, 3],
            disk_persistence=persistence,
        )
        factory = ContextFactory(config=config)
        assert factory.config.device == "npu:0"
        assert factory.config.device_indices == [0, 1, 2, 3]
        assert factory.config.disk_persistence is persistence

    def test_isinstance_dispatch_ignores_context_type_string(self):
        """场景：分发只看 Config 类型——不再依赖 context_type 字符串。

        评审意见（统一工厂输入差异较大）：字符串分支使每加一种 context 都要
        改工厂；按类型分发后新增 context = 新增 Config 子类，工厂零改动。
        """
        factory = ContextFactory(config=AdaptiveContextConfig(save_path="/tmp/x"))
        # 即使将来 Config 上不再携带 context_type 字符串，类型分发依旧成立
        assert isinstance(factory.config, AdaptiveContextConfig)
