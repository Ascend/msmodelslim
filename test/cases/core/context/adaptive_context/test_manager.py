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

test_manager
============

AdaptiveContextFactory 分布式创建路径镜像用例（review #59 逐文件镜像口径）。

AdaptiveSharedContext 的行为用例已迁移至同目录 test_shared_context.py
（review #59：AdaptiveSharedContext 的镜像归属其源文件）。

.. note::

    本用例 fork server 子进程；跨文件乱序（其它 NPU 文件先行初始化 NPU）
    时会因 fork 冲突失败，已加 ``@pytest.mark.forked`` 兜底。
"""

import pytest

from msmodelslim.core.context.adaptive_context.config_loader import AdaptiveConfig
from msmodelslim.core.context.adaptive_context.shared_context import AdaptiveSharedContext
from msmodelslim.infra.file_keyed_persistence import FileKeyedPersistence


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


class TestAdaptiveContextFactoryDistributed:
    """AdaptiveContextFactory 分布式创建路径（fork server 真实启动）。"""

    @pytest.mark.forked
    def test_create_returns_shared_context_when_distributed(self, tmp_disk_dir):
        """场景：AdaptiveContextFactory 分布式创建。

        预期：返回 AdaptiveSharedContext（验证 factory 路径不再 ImportError）。
        """
        from msmodelslim.core.context.adaptive_context.factory import AdaptiveContextFactory

        factory = AdaptiveContextFactory(
            context_type="adaptive",
            config=_cfg(tmp_disk_dir),
            save_path=tmp_disk_dir,
            disk_persistence=FileKeyedPersistence(root_dir=tmp_disk_dir),
        )
        ctx = factory.create(is_distributed=True)
        try:
            assert isinstance(ctx, AdaptiveSharedContext)
        finally:
            ctx.shutdown()
