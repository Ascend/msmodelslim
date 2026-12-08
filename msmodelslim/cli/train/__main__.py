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

from pathlib import Path

from msmodelslim.app.train.proxy import TrainProxyApplication
from msmodelslim.cli.utils import parse_device_string
from msmodelslim.core.train import TrainLauncher
from msmodelslim.model import PluginModelFactory


def main(args) -> None:
    """Validate train CLI arguments and dispatch the configured train task."""
    device_type, device_indices = parse_device_string(args.device)
    if getattr(args, "device_id", None):
        device_indices = list(args.device_id)

    app = TrainProxyApplication(
        model_factory=PluginModelFactory(),
        train_launcher=TrainLauncher(),
    )
    app.run(
        config_path=Path(args.config),
        model_path=Path(args.model_path),
        save_path=Path(args.save_path),
        device=device_type,
        device_indices=device_indices,
        model_type=args.model_type,
    )


__all__ = ["main"]
