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

AscendV1 format: save-side config (AscendV1QuantFormatConfig) and load-side
loader (AscendV1Format) + decoder (AscendV1FormatDecoder)；以及 ``save/`` 写出实现。

符号惰性导出，避免 ``from ...ascendV1_format.save...`` 时拉起 format/decoder 重依赖链。
"""

from __future__ import annotations

from typing import Any

# pylint: disable=undefined-all-variable
__all__ = [
    "AscendV1QuantFormatConfig",
    "AscendV1Format",
    "ASCENDV1_DESC_JSON_NAME",
]


def __getattr__(name: str) -> Any:
    if name == "AscendV1QuantFormatConfig":
        from .ascendV1 import AscendV1QuantFormatConfig

        return AscendV1QuantFormatConfig
    if name == "AscendV1Format":
        from .format import AscendV1Format

        return AscendV1Format
    if name == "ASCENDV1_DESC_JSON_NAME":
        from .format import ASCENDV1_DESC_JSON_NAME

        return ASCENDV1_DESC_JSON_NAME
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
