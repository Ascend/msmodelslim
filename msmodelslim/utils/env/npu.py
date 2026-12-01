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

NPU memory helpers. Detection failures are reported, never raised.
"""

from __future__ import annotations

import subprocess  # nosec B404
import sys
from typing import Tuple

# 查询在短命子进程内执行：torch_npu 的 mem_get_info 会初始化该卡 device context，
# 直接在本进程调用会让父进程（如量化预检）占住目标卡；子进程查完即退出即可释放。
# 结果以唯一前缀输出，父进程按前缀定位解析，避免被 torch_npu 初始化日志污染。
_MEM_MARK = "NPU_MEM"
_QUERY = "import sys,torch_npu;f,t=torch_npu.npu.mem_get_info(int(sys.argv[1]));print('NPU_MEM', int(f), int(t))"


def get_npu_memory(index: int) -> Tuple[int, int]:
    """Return ``(free, total)`` bytes via a short-lived subprocess, or ``(-1, -1)`` on failure."""
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        return -1, -1
    try:
        proc = subprocess.run(  # nosec B603
            [sys.executable, "-c", _QUERY, str(index)],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        if proc.returncode != 0:
            return -1, -1
        for line in proc.stdout.splitlines():
            if line.startswith(_MEM_MARK):
                _, free, total = line.split()
                free, total = int(free), int(total)
                if free < 0 or total <= 0 or free > total:
                    return -1, -1
                return free, total
        return -1, -1
    except Exception:
        return -1, -1
