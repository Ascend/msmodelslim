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

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict


class QuantConfigLoadInfra(ABC):
    """量化配置加载基础设施协议：从外部存储读取量化任务 payload。"""

    @abstractmethod
    def load_quant_config(self, config_path: Path) -> Dict[str, Any]:
        """
        从路径加载量化任务配置 payload（``apiversion`` + ``spec``）。

        Args:
            config_path: 配置文件路径

        Returns:
            可供 ``IQuantTaskFactory.create`` 使用的 mapping
        """
        ...
