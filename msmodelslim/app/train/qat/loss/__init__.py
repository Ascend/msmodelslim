#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
Copyright (c) 2026 Huawei Technologies Co., Ltd.
msmodelslim is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

# Importing the package registers all built-in QAT losses.
from msmodelslim.app.train.qat.loss import chunked_ce as _chunked_ce  # noqa: F401
from msmodelslim.app.train.qat.loss.chunked_ce import (
    ChunkedCrossEntropyLoss,
    LossOnlyOutput,
    capture_backbone_hidden,
    chunked_shifted_cross_entropy,
    count_shifted_ce_tokens,
)
from msmodelslim.app.train.qat.loss.registry import lookup, register, registered_types, require

__all__ = [
    "ChunkedCrossEntropyLoss",
    "LossOnlyOutput",
    "capture_backbone_hidden",
    "chunked_shifted_cross_entropy",
    "count_shifted_ce_tokens",
    "lookup",
    "register",
    "registered_types",
    "require",
]
