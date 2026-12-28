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
"""

import inspect

from torch import nn

from msmodelslim.core.runner.hook_interface import HookInterface


class _MinimalHook:
    """最简结构化实现：不继承协议，仅提供两个回调方法。"""

    def __init__(self) -> None:
        self.started = []
        self.ended = []

    def on_layer_start(self, name: str, module: nn.Module) -> None:
        self.started.append((name, module))

    def on_layer_end(self, name: str, module: nn.Module, elapsed: float) -> None:
        self.ended.append((name, module, elapsed))


class TestHookInterface:
    """Tests for HookInterface."""

    def test_minimal_implementation_receives_layer_callbacks(self):
        """场景：最简结构化实现。预期：开始/结束回调可调用并记录参数。"""
        hook = _MinimalHook()
        module = nn.Linear(2, 2)

        hook.on_layer_start("layer0", module)
        hook.on_layer_end("layer0", module, 1.25)

        assert hook.started == [("layer0", module)]
        assert hook.ended == [("layer0", module, 1.25)]

    def test_hook_interface_is_protocol_with_layer_callbacks(self):
        """场景：检查协议声明。预期：为 Protocol 且声明 on_layer_start / on_layer_end。"""
        assert getattr(HookInterface, "_is_protocol", False)
        assert list(inspect.signature(HookInterface.on_layer_start).parameters) == ["self", "name", "module"]
        assert list(inspect.signature(HookInterface.on_layer_end).parameters) == [
            "self",
            "name",
            "module",
            "elapsed",
        ]
