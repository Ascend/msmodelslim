#!/usr/bin/env python
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodelslim is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Train app package: proxy dispatch lives under ``app.train.proxy``."""

from typing import Any

from msmodelslim.app.train.proxy import TrainTask, TrainTaskConfig

__all__ = [
    "TrainProxyApplication",  # pylint: disable=undefined-all-variable
    "TrainTask",
    "TrainTaskConfig",
]


def __getattr__(name: str) -> Any:
    if name == "TrainProxyApplication":
        from msmodelslim.app.train.proxy.application import TrainProxyApplication

        return TrainProxyApplication
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
