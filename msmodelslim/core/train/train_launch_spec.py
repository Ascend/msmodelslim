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

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from msmodelslim.core.const import DeviceType


@dataclass(frozen=True)
class TrainLaunchSpec:
    """In-memory parent-to-accelerate launch parameters. Never persisted or pickled."""

    config_path: Path
    model_path: Path
    model_type: str
    save_path: Path
    device: DeviceType
    device_indices: Optional[List[int]]
    master_port: str
    log_level: str
    entry_module: str = "msmodelslim.core.train.rank_worker"

    @property
    def num_processes(self) -> int:
        """One process per selected device; an omitted/empty selection means one process."""
        return len(self.device_indices) if self.device_indices else 1
