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

V0 量化执行应用。``V0QuantApplication`` 懒导出；任务配置请从
``msmodelslim.core.task.quant.v0`` 导入。
"""

from typing import Any

__all__ = [
    "V0QuantApplication",  # pylint: disable=undefined-all-variable
]


def __getattr__(name: str) -> Any:
    if name == "V0QuantApplication":
        from .application import V0QuantApplication

        return V0QuantApplication
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
