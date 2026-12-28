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

from typing import Protocol

from torch import nn


class HookInterface(Protocol):
    """Layer lifecycle hook invoked by runners around each processed layer.

    A structural protocol: implementations only provide the two methods below, no
    inheritance required. The runner isolates hook failures and carries the hook
    into every spawned DP worker.

    Hooks are read-only: they report on layer events and must not modify the
    model, request, processor behavior or quantization result.
    """

    def on_layer_start(self, name: str, module: nn.Module) -> None:
        """Called after a layer request is produced and before any processor runs."""
        ...

    def on_layer_end(self, name: str, module: nn.Module, elapsed: float) -> None:
        """Called after every processor of the layer ran; ``elapsed`` is in seconds."""
        ...
