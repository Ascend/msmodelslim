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

from msmodelslim.core.task.quant.interface import IQuantTask


class QuantConfigExportInfra(ABC):
    """量化配置导出基础设施协议。"""

    @abstractmethod
    def export_quant_config(self, quant_task: IQuantTask, model_type: str, save_path: Path) -> None:
        """
        导出本次量化使用的完整配置到文件。

        Args:
            quant_task: 量化任务，配置通过 config 属性取得
            model_type: 模型类型，用于生成输出文件名
            save_path: 保存路径，配置文件的输出目录

        Returns:
            None

        Raises:
            IOError: 文件写入失败时可能抛出
            ValueError: 参数无效时可能抛出
        """
        ...
