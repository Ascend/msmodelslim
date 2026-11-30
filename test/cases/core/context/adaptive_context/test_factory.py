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

test_factory
============

AdaptiveContextFactory 用例（review #51）：create 的异常路径（非 adaptive
→ SchemaValidateError）与本地路径（is_distributed=False → AdaptiveLocalContext）。
分布式路径由 test_manager.py（独立进程）覆盖。
"""

import pytest

from msmodelslim.core.context.adaptive_context.factory import AdaptiveContextFactory
from msmodelslim.infra.file_keyed_persistence import FileKeyedPersistence
from msmodelslim.utils.exception import SchemaValidateError


class TestAdaptiveContextFactory:
    def test_create_raises_when_context_type_not_adaptive(self):
        """场景：context_type='default'（误用本工厂）。

        预期：抛 SchemaValidateError（AdaptiveContextFactory 仅支持 adaptive，
        default 应走外层 ContextFactory——review #51 异常路径用例）。
        """
        factory = AdaptiveContextFactory(context_type="default")
        with pytest.raises(SchemaValidateError, match="only supports context_type='adaptive'"):
            factory.create(is_distributed=False)

    def test_create_returns_local_context_when_not_distributed(self, tmp_disk_dir):
        """场景：adaptive + 单进程。预期：返回 AdaptiveLocalContext（本地路径）。"""
        factory = AdaptiveContextFactory(
            context_type="adaptive",
            save_path=str(tmp_disk_dir),
            device="cpu",
            disk_persistence=FileKeyedPersistence(root_dir=str(tmp_disk_dir)),
        )
        ctx = factory.create(is_distributed=False)
        from msmodelslim.core.context.adaptive_context.context import AdaptiveLocalContext

        assert isinstance(ctx, AdaptiveLocalContext)
        assert ctx.is_enable_debug() is False
