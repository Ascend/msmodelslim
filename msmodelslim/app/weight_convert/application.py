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

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from msmodelslim.app.quant.common import (
    create_quant_task_from_path,
    log_entry_params,
    require_injected,
    run_quant_entry_precheck,
)
from msmodelslim.app.quant.quant_config_export_infra import QuantConfigExportInfra
from msmodelslim.app.quant.quant_config_load_infra import QuantConfigLoadInfra
from msmodelslim.core.const import DeviceType
from msmodelslim.core.convert.config import ConvertConfig
from msmodelslim.core.convert.factory import create_convert_pipeline
from msmodelslim.core.task.quant.interface import IQuantTaskFactory
from msmodelslim.core.task.convert.config_mapper import spec_to_convert_config
from msmodelslim.core.task.convert.task import ConvertQuantTask
from msmodelslim.utils.exception import SchemaValidateError
from msmodelslim.utils.exception_decorator import exception_catcher
from msmodelslim.utils.logging import get_logger, logger_setter
from msmodelslim.utils.validation.conversion import convert_to_writable_dir


@logger_setter("msmodelslim.app.weight_convert")
class WeightConvertApplication:
    """权重转换应用：仅用 ``model_path`` / ``save_path`` 驱动 ``core.convert``，不加载模型适配器。

    可独立调用 ``convert``；也可由 ``ModelQuantApplication`` / ``OneClickQuantApplication``
    （``apiversion: modelslim_convert``）调用 ``execute_task``。
    转换框架也可直接 ``create_convert_pipeline().run(ConvertConfig)``。

    对外阶段::

        build_convert_config → validate_paths → clear_save_path → run_pipeline
    """

    def __init__(
        self,
        task_factory: IQuantTaskFactory,
        quant_config_export_infra: Optional[QuantConfigExportInfra] = None,
        quant_config_load_infra: Optional[QuantConfigLoadInfra] = None,
        **kwargs,
    ):
        owner = self.__class__.__name__
        self._task_factory = require_injected("task_factory", task_factory, owner, IQuantTaskFactory)
        self.quant_config_export_infra = quant_config_export_infra
        self.quant_config_load_infra = quant_config_load_infra

    @exception_catcher
    def convert(
        self,
        model_path: str,
        save_path: str,
        config_path: str,
        device_type: DeviceType = DeviceType.NPU,
        device_index: Optional[List[int]] = None,
    ) -> None:
        """产品总入口：YAML + 路径 → 校验 → Task → ``execute_task``。不需要 ``model_type``。"""
        run_quant_entry_precheck(
            model_type=None,
            model_path=model_path,
            save_path=save_path,
            device_type=device_type,
            device_index=device_index,
            config_path=config_path,
            require_model_type=False,
            require_config_path=True,
        )
        model_path = Path(model_path).resolve()
        save_path = Path(convert_to_writable_dir(save_path))
        config_path = Path(config_path).resolve()
        log_entry_params(
            None,
            model_path,
            save_path,
            device_type,
            device_index,
            config_path=config_path,
        )
        task = create_quant_task_from_path(
            config_path, self._task_factory, self.quant_config_load_infra, self.__class__.__name__
        )
        if not isinstance(task, ConvertQuantTask):
            raise SchemaValidateError(
                f"{self.__class__.__name__} expects ConvertQuantTask, got {type(task).__name__}",
                action="Please use the matching config or entry.",
            )
        if self.quant_config_export_infra is not None:
            self.quant_config_export_infra.export_quant_config(task, "convert", save_path)

        get_logger().info("===========CONVERT WEIGHTS===========")
        self.execute_task(
            task=task,
            model_path=model_path,
            save_path=save_path,
            device=device_type,
            device_indices=device_index,
        )
        get_logger().info("===========SUCCESS===========")

    def execute_task(
        self,
        task: ConvertQuantTask,
        model_path: Path,
        save_path: Optional[Path] = None,
        device: DeviceType = DeviceType.NPU,
        device_indices: Optional[List[int]] = None,
    ) -> None:
        """编排转换：仅依赖路径与 ConvertQuantTask，不加载模型。"""
        if save_path is None:
            raise SchemaValidateError(
                "modelslim_convert requires save_path",
                action="Please pass a writable --save_path for converted weights.",
            )

        convert_config = self.build_convert_config(
            task=task,
            model_path=model_path,
            save_path=save_path,
            device=device,
            device_indices=device_indices,
        )
        get_logger().info(
            "==========CONVERT: model_path=%s save_path=%s device=%s device_indices=%s==========",
            convert_config.model_path,
            convert_config.save_path,
            device.value,
            device_indices,
        )
        self.validate_paths(model_path, save_path)
        self.clear_save_path(save_path)
        self.run_pipeline(convert_config)
        get_logger().info("==========CONVERT: END==========")

    def build_convert_config(
        self,
        task: ConvertQuantTask,
        model_path: Path,
        save_path: Path,
        device: DeviceType = DeviceType.NPU,
        device_indices: Optional[List[int]] = None,
    ) -> ConvertConfig:
        return spec_to_convert_config(
            spec=task.config.spec,
            model_path=str(model_path),
            save_path=str(save_path),
            device=device,
            device_indices=device_indices,
        )

    def validate_paths(self, model_path, save_path: Path) -> None:
        model_path_res = Path(model_path).resolve()
        save_path_res = Path(save_path).resolve()
        if save_path_res == model_path_res or model_path_res in save_path_res.parents:
            raise SchemaValidateError(
                f"save_path ({save_path}) must not be the model_path or inside it "
                f"({model_path}); refusing to overwrite source weights",
                action="Please choose a save_path outside the source model directory.",
            )

    def clear_save_path(self, save_path: Path) -> None:
        if not save_path.exists():
            return
        for item in save_path.iterdir():
            if item.is_file() and item.suffix == ".safetensors":
                item.unlink()
        get_logger().info("Cleared previous convert safetensors under save_path: %s", save_path)

    def run_pipeline(self, convert_config: ConvertConfig) -> None:
        pipeline = create_convert_pipeline()
        pipeline.run(convert_config)
