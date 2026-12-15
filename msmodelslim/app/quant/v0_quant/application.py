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

# pylint: disable=duplicate-code

import os
from pathlib import Path
from typing import Any, List, Optional, Tuple

import torch

from msmodelslim.app.quant.common import (
    create_quant_task_from_path,
    log_entry_params,
    require_injected,
    run_quant_entry_precheck,
)
from msmodelslim.app.quant.v0_quant.dataset_loader_infra import DatasetLoaderInfra
from msmodelslim.app.quant.model_quant.key_info_persistence_infra import KeyInfoPersistenceInfra
from msmodelslim.app.quant.quant_config_export_infra import QuantConfigExportInfra
from msmodelslim.app.quant.quant_config_load_infra import QuantConfigLoadInfra
from msmodelslim.core.const import DeviceType
from msmodelslim.core.context.interface import IContextFactory
from msmodelslim.core.task.quant.interface import IQuantTaskFactory
from msmodelslim.core.task.quant.v0.config import ModelslimV0QuantConfig
from msmodelslim.core.task.quant.v0.task import V0QuantTask
from msmodelslim.model import IModel, IModelFactory
from msmodelslim.pytorch.llm_ptq.anti_outlier import (  # pylint: disable=no-name-in-module
    AntiOutlier,
    AntiOutlierConfig,
)
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import (  # pylint: disable=no-name-in-module
    Calibrator,
    QuantConfig,
)
from msmodelslim.utils.exception import SchemaValidateError, ToDoError
from msmodelslim.utils.exception_decorator import exception_catcher
from msmodelslim.utils.logging import get_logger, logger_setter
from msmodelslim.utils.security import safe_copy_file
from msmodelslim.utils.validation.conversion import convert_to_writable_dir
from .calib_data import normalize_calib_data_for_calibrator
from .v0_quant_interface import V0QuantInterface


def copy_files(input_path, output_path):
    for file in os.listdir(input_path):
        if not any((file.endswith(subfix) for subfix in [".json", ".py"])):
            continue
        if any((file.endswith(subfix) for subfix in ["index.json"])):
            continue
        ori_file = os.path.join(input_path, file)
        dest_file = os.path.join(output_path, file)
        safe_copy_file(src_path=ori_file, dest_path=dest_file)
        os.chmod(dest_file, int("600", 8))


@logger_setter("msmodelslim.app.quant.v0_quant")
class V0QuantApplication:
    """V0 量化独立入口。

    对外阶段::

        prepare_runtime → prepare_datasets → load_model → anti_outlier → calibrate → persist
    """

    def __init__(
        self,
        dataset_loader: DatasetLoaderInfra,
        task_factory: IQuantTaskFactory,
        model_factory: Optional[IModelFactory] = None,
        quant_config_export_infra: Optional[QuantConfigExportInfra] = None,
        quant_config_load_infra: Optional[QuantConfigLoadInfra] = None,
        context_factory: Optional[IContextFactory] = None,
        debug_info_persistence: Optional[KeyInfoPersistenceInfra] = None,
        **kwargs,
    ):
        owner = self.__class__.__name__
        self.dataset_loader = require_injected("dataset_loader", dataset_loader, owner, DatasetLoaderInfra)
        self._task_factory = require_injected("task_factory", task_factory, owner, IQuantTaskFactory)
        self.model_factory = model_factory
        self.quant_config_export_infra = quant_config_export_infra
        self.quant_config_load_infra = quant_config_load_infra
        self.context_factory = context_factory
        self.debug_info_persistence = debug_info_persistence

    @exception_catcher
    def quant(
        self,
        model_type: Optional[str],
        model_path: str,
        save_path: str,
        config_path: str,
        device_type: DeviceType = DeviceType.NPU,
        device_index: Optional[List[int]] = None,
        trust_remote_code: bool = False,
    ) -> None:
        run_quant_entry_precheck(
            model_type=model_type,
            model_path=model_path,
            save_path=save_path,
            device_type=device_type,
            device_index=device_index,
            config_path=config_path,
            trust_remote_code=trust_remote_code,
            require_model_type=True,
            require_config_path=True,
        )
        model_path = Path(model_path).resolve()
        save_path = Path(convert_to_writable_dir(save_path))
        config_path = Path(config_path).resolve()
        log_entry_params(
            model_type,
            model_path,
            save_path,
            device_type,
            device_index,
            config_path=config_path,
            trust_remote_code=trust_remote_code,
        )
        task = create_quant_task_from_path(
            config_path, self._task_factory, self.quant_config_load_infra, self.__class__.__name__
        )
        if not isinstance(task, V0QuantTask):
            raise SchemaValidateError(
                f"{self.__class__.__name__} expects V0QuantTask, got {type(task).__name__}",
                action="Please use the matching config or entry.",
            )
        if self.quant_config_export_infra is not None:
            self.quant_config_export_infra.export_quant_config(task, model_type, save_path)

        get_logger().info("===========ANALYSE MODEL===========")
        model_adapter = self.create_model_adapter(model_type, model_path, trust_remote_code)

        get_logger().info("===========QUANTIZE MODEL===========")
        self.execute_task(
            task=task,
            model_adapter=model_adapter,
            save_path=save_path,
            device=device_type,
            device_indices=device_index,
        )
        get_logger().info("===========SUCCESS===========")

    def execute_task(
        self,
        task: V0QuantTask,
        model_adapter: V0QuantInterface,
        save_path: Optional[Path] = None,
        device: DeviceType = DeviceType.NPU,
        device_indices: Optional[List[int]] = None,
    ) -> None:
        if device_indices is not None:
            get_logger().warning(
                "Specifying device indices is not supported in %s. Device indices will be ignored.",
                self.__class__.__name__,
            )
        self.prepare_runtime(device)

        get_logger().info("==========QUANTIZATION: PREPARE DATASET==========")
        calib_data, anti_data = self.prepare_datasets(task.config, model_adapter, device)

        get_logger().info("==========QUANTIZATION: LOAD MODEL==========")
        model = self.load_model(model_adapter, device)

        if task.config.spec.anti_cfg is not None:
            get_logger().info("==========QUANTIZATION: ANTI OUTLIER==========")
            self.anti_outlier(task.config, model, anti_data, device)

        get_logger().info("==========QUANTIZATION: CALIBRATION==========")
        calibrator = self.calibrate(task.config, model, calib_data, device)

        if save_path:
            get_logger().info("==========QUANTIZATION: PERSIST==========")
        self.persist(calibrator, task.config, model_adapter, save_path)
        get_logger().info("==========QUANTIZATION: END==========")

    def prepare_runtime(self, device: DeviceType = DeviceType.NPU) -> None:
        if device == DeviceType.NPU:
            torch.npu.set_compile_mode(jit_compile=False)

    def prepare_datasets(
        self,
        quant_config: ModelslimV0QuantConfig,
        model_adapter: V0QuantInterface,
        device: DeviceType = DeviceType.NPU,
    ) -> Tuple[Any, Any]:
        anti_dataset = quant_config.spec.anti_dataset
        calib_dataset = quant_config.spec.calib_dataset
        batch_size = quant_config.spec.batch_size
        calib_data = None
        uses_image_calib = model_adapter.uses_image_calib()

        if calib_dataset is not None:
            get_logger().info("prepare calib_data from %s", calib_dataset)
            dataset = self.dataset_loader.get_dataset_by_name(calib_dataset)
            calib_data = model_adapter.handle_dataset(dataset=dataset, device=device)
            if uses_image_calib:
                calib_data = normalize_calib_data_for_calibrator(calib_data)
            get_logger().info("prepare calib_data from %s success", calib_dataset)

        anti_data = calib_data
        if anti_dataset is not None:
            get_logger().info("prepare anti_data from %s", anti_dataset)
            dataset = self.dataset_loader.get_dataset_by_name(anti_dataset)
            anti_data = model_adapter.handle_dataset_by_batch(dataset=dataset, batch_size=batch_size, device=device)
            if uses_image_calib:
                anti_data = normalize_calib_data_for_calibrator(anti_data)
            get_logger().info("prepare anti_data from %s success", anti_dataset)
        return calib_data, anti_data

    def load_model(self, model_adapter: V0QuantInterface, device: DeviceType = DeviceType.NPU):
        model = model_adapter.load_model(device=device)
        get_logger().info("load model from %s success", model_adapter.model_path)
        return model

    def anti_outlier(
        self,
        quant_config: ModelslimV0QuantConfig,
        model,
        anti_data,
        device: DeviceType = DeviceType.NPU,
    ) -> None:
        if quant_config.spec.anti_cfg is None:
            return
        get_logger().debug("anti outlier config: %s", quant_config.spec.anti_cfg)
        anti_cfg = AntiOutlierConfig(dev_type=device.value, **quant_config.spec.anti_cfg)
        outlier = AntiOutlier(model=model, calib_data=anti_data, cfg=anti_cfg, **quant_config.spec.anti_params)
        outlier.process()
        get_logger().info("anti outlier success")

    def calibrate(
        self,
        quant_config: ModelslimV0QuantConfig,
        model,
        calib_data,
        device: DeviceType = DeviceType.NPU,
    ):
        get_logger().debug("calibration config: %s", quant_config.spec.calib_cfg)
        use_fa_quant = bool(quant_config.spec.calib_cfg.pop("use_fa_quant", False))
        fa_amp = quant_config.spec.calib_cfg.pop("fa_amp", 0)
        calib_cfg = QuantConfig(dev_type=device.value, **quant_config.spec.calib_cfg)
        if use_fa_quant:
            calib_cfg = calib_cfg.fa_quant(fa_amp=fa_amp)
        calibrator = Calibrator(model=model, cfg=calib_cfg, calib_data=calib_data, **quant_config.spec.calib_params)
        calibrator.run()
        get_logger().info("calibration success")
        return calibrator

    def persist(
        self,
        calibrator,
        quant_config: ModelslimV0QuantConfig,
        model_adapter: V0QuantInterface,
        save_path: Optional[Path],
    ) -> None:
        if not save_path:
            get_logger().warning("save_path is not provided, skip persist")
            return
        calibrator.save(
            output_path=str(save_path),
            json_name="quant_model_description.json",
            save_type=["ascendV1"],
            **quant_config.spec.calib_save_params,
        )
        copy_files(str(model_adapter.model_path), str(save_path))
        model_adapter.modelslim_v0_save_postprocess(str(save_path))

    def create_model_adapter(self, model_type, model_path, trust_remote_code) -> IModel:
        if self.model_factory is None:
            raise ToDoError(
                "model_factory is required",
                action="Please inject model_factory when constructing this Application.",
            )
        model_adapter = self.model_factory.create(model_type, model_path, trust_remote_code)
        get_logger().info("Using model adapter %s.", model_adapter.__class__.__name__)
        return model_adapter
