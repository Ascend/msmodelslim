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

__all__ = [
    "AscendV1Saver",
    "AscendV1Config",
    "MindIEFormatSaver",
    "MindIEFormatConfig",
    "AscendV1SaveInterface",
    "DistributedAscendV1Saver",
    "DistributedAscendV1Config",
    "convert_to_distributed_config_if_needed",
    "upgrade_ascendv1_for_distributed",
]

from .ascendv1 import AscendV1Saver, AscendV1Config
from .mindie_format import MindIEFormatSaver, MindIEFormatConfig
from .interface import AscendV1SaveInterface
from .ascendv1_distributed import (
    DistributedAscendV1Saver,
    DistributedAscendV1Config,
    convert_to_distributed_config_if_needed,
    upgrade_ascendv1_for_distributed,
)
