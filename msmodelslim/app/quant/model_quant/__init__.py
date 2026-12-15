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

指定配置量化入口。``ModelQuantApplication`` 懒导出，避免
dispatcher → key_info_persistence_infra → 本 __init__ → application → dispatcher
的循环导入。任务协议请从 ``msmodelslim.core.task.quant`` 导入。
"""

from typing import Any

__all__ = [
    "ModelQuantApplication",  # pylint: disable=undefined-all-variable
]


def __getattr__(name: str) -> Any:
    if name == "ModelQuantApplication":
        from msmodelslim.app.quant.model_quant.application import ModelQuantApplication

        return ModelQuantApplication
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
