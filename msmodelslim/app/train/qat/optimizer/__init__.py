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

# Importing the package registers all built-in QAT optimizers.
from msmodelslim.app.train.qat.optimizer import log_space as _log_space  # noqa: F401
from msmodelslim.app.train.qat.optimizer.qparam_group_builder import (
    QParamGroupBuilder,
    matches_qparam,
)
from msmodelslim.app.train.qat.optimizer.log_space import RelativeAlphaAdamW
from msmodelslim.app.train.qat.optimizer.registry import (
    is_registered,
    lookup,
    register,
    registered_types,
    resolve,
)

__all__ = [
    "QParamGroupBuilder",
    "RelativeAlphaAdamW",
    "is_registered",
    "lookup",
    "matches_qparam",
    "register",
    "registered_types",
    "resolve",
]
