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

权重转换应用入口。``WeightConvertApplication`` 懒导出；
任务配置请从 ``msmodelslim.core.task.convert`` 导入。
"""

from typing import Any

__all__ = [
    "WeightConvertApplication",  # pylint: disable=undefined-all-variable
]


def __getattr__(name: str) -> Any:
    if name == "WeightConvertApplication":
        from .application import WeightConvertApplication

        return WeightConvertApplication
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
