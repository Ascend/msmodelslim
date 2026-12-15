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

import os
from pathlib import Path

from msmodelslim.app.quant.model_quant import ModelQuantApplication  # pylint: disable=no-name-in-module
from msmodelslim.app.quant.one_click_quant import OneClickQuantApplication
from msmodelslim.cli.utils import parse_device_string
from msmodelslim.core.context import AdaptiveContextConfig, ContextConfig, ContextFactory
from msmodelslim.core.task.practice.factory import PracticeFactory
from msmodelslim.core.task.quant.factory import QuantTaskFactory
from msmodelslim.infra.file_dataset_loader import FileDatasetLoader
from msmodelslim.infra.dataset_loader.vlm_dataset_loader import VLMDatasetLoader
from msmodelslim.infra.plugin_practice_dirs import discover_plugin_practice_dirs
from msmodelslim.infra.yaml_practice_manager import YamlPracticeManager
from msmodelslim.infra.debug_info_persistence import DebugInfoPersistence
from msmodelslim.infra.yaml_quant_config_exporter import YamlQuantConfigExporter
from msmodelslim.infra.yaml_quant_config_loader import YamlQuantConfigLoader
from msmodelslim.model import PluginModelFactory
from msmodelslim.utils.config import msmodelslim_config
from msmodelslim.utils.security.path import get_valid_read_path


def get_practice_dir():
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    lab_practice_dir = os.path.abspath(os.path.join(cur_dir, '../../lab_practice'))
    lab_practice_dir = get_valid_read_path(lab_practice_dir, is_dir=True)
    return Path(lab_practice_dir)


def get_dataset_dir():
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    lab_calib_dir = os.path.abspath(os.path.join(cur_dir, '../../lab_calib'))
    lab_calib_dir = get_valid_read_path(lab_calib_dir, is_dir=True)
    return Path(lab_calib_dir)


def main(args):
    config_dir = get_practice_dir()
    custom_practice_dir = msmodelslim_config.env_vars.custom_practice_repo
    custom_practice_path = Path(custom_practice_dir) if custom_practice_dir else None
    plugin_dirs = discover_plugin_practice_dirs()
    practice_manager = YamlPracticeManager(
        official_config_dir=config_dir,
        custom_config_dir=custom_practice_path,
        third_party_config_dirs=plugin_dirs if plugin_dirs else None,
    )
    dataset_dir = get_dataset_dir()
    dataset_loader = FileDatasetLoader(dataset_dir)
    vlm_dataset_loader = VLMDatasetLoader(dataset_dir)
    device_type, device_index = parse_device_string(args.device)
    if getattr(args, 'device_id', None):
        device_index = list(args.device_id)

    debug_info_persistence = None
    if args.debug:
        debug_info_persistence = DebugInfoPersistence(save_dir=args.save_path)

    # Context type: read from config.ini [Context] context_type
    from msmodelslim.core.context.adaptive_context.config_loader import load_adaptive_config, load_context_type

    context_type = load_context_type()
    # 磁盘层按键持久化基础设施（组合根注入，review #41：领域层不直接 new 基础设施）
    from msmodelslim.infra.file_keyed_persistence import create_run_scoped_persistence

    disk_persistence = create_run_scoped_persistence(load_adaptive_config().resolve_disk_dir(args.save_path))

    # adaptive 上下文的 device_indices 复用上方 parse_device_string 的解析结果
    # （review #45 单一解析来源：--device_id 覆盖必须传导到链路上所有消费方，
    # 禁止对 args.device 再拆一遍——否则量化与上下文绑卡各算一套）。
    context_factory = ContextFactory(
        config=(
            # args → Config 的映射在组合根完成，core 层不感知 CLI 产物
            AdaptiveContextConfig(
                enable_debug=args.debug,
                save_path=args.save_path,
                device=getattr(args, "device", None),
                device_indices=device_index,
                disk_persistence=disk_persistence,
            )
            if context_type == "adaptive"
            else ContextConfig(enable_debug=args.debug)
        )
    )
    quant_config_exporter = YamlQuantConfigExporter()
    quant_config_loader = YamlQuantConfigLoader()
    model_factory = PluginModelFactory()

    # --config / --quant_type 互斥由 argparse 保证；二者都不传则走 one_click（默认 w8a8）
    config_path = getattr(args, 'config_path', None)
    common_kwargs = dict(
        model_factory=model_factory,
        dataset_loader=dataset_loader,
        vlm_dataset_loader=vlm_dataset_loader,
        context_factory=context_factory,
        debug_info_persistence=debug_info_persistence,
        quant_config_export_infra=quant_config_exporter,
    )

    quant_task_factory = QuantTaskFactory()
    if config_path:
        app = ModelQuantApplication(
            quant_task_factory=quant_task_factory,
            quant_config_load_infra=quant_config_loader,
            **common_kwargs,
        )
        app.quant(
            model_type=args.model_type,
            model_path=args.model_path,
            save_path=args.save_path,
            device_type=device_type,
            device_index=device_index,
            config_path=config_path,
            trust_remote_code=args.trust_remote_code,
        )
    else:
        app = OneClickQuantApplication(
            practice_manager=practice_manager,
            practice_factory=PracticeFactory(quant_task_factory=quant_task_factory),
            quant_task_factory=quant_task_factory,
            **common_kwargs,
        )
        app.quant(
            model_type=args.model_type,
            model_path=args.model_path,
            save_path=args.save_path,
            device_type=device_type,
            device_index=device_index,
            quant_type=getattr(args, 'quant_type', None),
            trust_remote_code=args.trust_remote_code,
            tag=getattr(args, 'tag', None),
        )
