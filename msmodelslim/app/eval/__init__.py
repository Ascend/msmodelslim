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

推理评估入口。``InferenceApplication`` 懒导出，避免导入协议时拉起执行链。
"""

from typing import Any

from .result_displayer_infra import InferenceResultDisplayerInfra

__all__ = [
    "InferenceApplication",  # pylint: disable=undefined-all-variable
    "InferenceResultDisplayerInfra",
]


def __getattr__(name: str) -> Any:
    if name == "InferenceApplication":
        from .application import InferenceApplication

        return InferenceApplication
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
