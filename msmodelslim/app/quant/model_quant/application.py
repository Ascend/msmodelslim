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

from pathlib import Path
from typing import List, Optional

from msmodelslim.app.quant.common import (
    apply_model_adapter_spec,
    log_entry_params,
    require_injected,
    run_quant_entry_precheck,
)
from msmodelslim.app.quant.dispatcher import (
    CONVERT_APIVERSION,
    QuantDispatcher,
    require_supported_apiversion,
)
from msmodelslim.app.quant.llm_quant.dataset_loader_infra import (
    DatasetLoaderInfra as LLMDatasetLoaderInfra,
)
from msmodelslim.app.quant.model_quant.key_info_persistence_infra import KeyInfoPersistenceInfra
from msmodelslim.app.quant.vlm_quant.dataset_loader_infra import (
    DatasetLoaderInfra as VLMDatasetLoaderInfra,
)
from msmodelslim.app.quant.quant_config_export_infra import QuantConfigExportInfra
from msmodelslim.app.quant.quant_config_load_infra import QuantConfigLoadInfra
from msmodelslim.app.quant.sd_quant.application import SdQuantApplication
from msmodelslim.app.quant.vlm_quant.application import VlmQuantApplication
from msmodelslim.app.weight_convert.application import WeightConvertApplication
from msmodelslim.core.const import DeviceType
from msmodelslim.core.context.interface import IContextFactory
from msmodelslim.core.task.quant.interface import IQuantTaskFactory, IQuantTask
from msmodelslim.model import IModel, IModelFactory
from msmodelslim.utils.exception import SchemaValidateError, UnsupportedError
from msmodelslim.utils.exception_decorator import exception_catcher
from msmodelslim.utils.logging import get_logger, logger_setter
from msmodelslim.utils.validation.conversion import convert_to_writable_dir


def _check_model_type_transformers(model_adapter: IModel, apiversion: str) -> None:
    """拒绝用通用 transformers 适配器跑 VLM / SD 量化。"""
    if not hasattr(model_adapter, "get_model_type"):
        return
    model_type = model_adapter.get_model_type()
    if model_type == "transformers" and apiversion == "multimodal_vlm_modelslim_v1":
        raise UnsupportedError(
            "VLM quantization is not supported for model_type transformers",
            action="Please use a dedicated model adapter for multimodal models",
        )
    if model_type == "transformers" and apiversion == "multimodal_sd_modelslim_v1":
        raise UnsupportedError(
            "DiT quantization is not supported for model_type transformers",
            action="Please use a dedicated model adapter for multimodal models",
        )


@logger_setter("msmodelslim.app.quant.model_quant")
class ModelQuantApplication:
    """文件路径配置入口。

    加载量化任务配置（忽略 ``metadata``），按 ``apiversion`` 分发到
    ``QuantDispatcher`` 或 ``WeightConvertApplication``。
    """

    def __init__(
        self,
        model_factory: IModelFactory,
        quant_task_factory: IQuantTaskFactory,
        quant_config_load_infra: QuantConfigLoadInfra,
        dataset_loader: LLMDatasetLoaderInfra,
        context_factory: IContextFactory,
        vlm_dataset_loader: VLMDatasetLoaderInfra,
        debug_info_persistence: Optional[KeyInfoPersistenceInfra] = None,
        quant_config_export_infra: Optional[QuantConfigExportInfra] = None,
    ):
        owner = self.__class__.__name__
        self.model_factory = require_injected("model_factory", model_factory, owner, IModelFactory)
        self._quant_task_factory = require_injected("quant_task_factory", quant_task_factory, owner, IQuantTaskFactory)
        self.quant_config_load_infra = require_injected(
            "quant_config_load_infra", quant_config_load_infra, owner, QuantConfigLoadInfra
        )
        self.quant_config_export_infra = quant_config_export_infra
        self._dispatcher = QuantDispatcher(
            dataset_loader=require_injected("dataset_loader", dataset_loader, owner, LLMDatasetLoaderInfra),
            context_factory=require_injected("context_factory", context_factory, owner, IContextFactory),
            vlm_dataset_loader=require_injected("vlm_dataset_loader", vlm_dataset_loader, owner, VLMDatasetLoaderInfra),
            task_factory=self._quant_task_factory,
            debug_info_persistence=debug_info_persistence,
        )

    def execute_task(
        self,
        task: IQuantTask,
        model_adapter,
        save_path: Optional[Path] = None,
        device: DeviceType = DeviceType.NPU,
        device_indices: Optional[List[int]] = None,
    ) -> None:
        """已有 task + model_adapter 时的编排入口（供 auto_tuning 等应用调用）。"""
        model_type = getattr(model_adapter, "get_model_type", lambda: None)()
        apply_model_adapter_spec(
            self.model_factory,
            model_adapter,
            model_type,
            task.config.spec,
        )
        self._dispatcher.execute_task(
            task=task,
            model_adapter=model_adapter,
            save_path=save_path,
            device=device,
            device_indices=device_indices,
        )

    def load_quant_task(self, config_path: Path) -> IQuantTask:
        quant_task = self._quant_task_factory.create(self.quant_config_load_infra.load_quant_config(config_path))
        get_logger().info("Model Quant apply config_path: %s", config_path)
        return quant_task

    @exception_catcher
    def quant(
        self,
        model_type: Optional[str],
        model_path: str,
        save_path: str,
        device_type: DeviceType = DeviceType.NPU,
        device_index: Optional[List[int]] = None,
        config_path: Optional[str] = None,
        trust_remote_code: bool = False,
    ):
        run_quant_entry_precheck(
            model_type=model_type,
            model_path=model_path,
            save_path=save_path,
            device_type=device_type,
            device_index=device_index,
            config_path=config_path,
            trust_remote_code=trust_remote_code,
            require_config_path=True,
            require_model_type=False,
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

        quant_task = self.load_quant_task(config_path)
        apiversion = quant_task.config.apiversion
        require_supported_apiversion(apiversion)
        if model_type is None and apiversion != CONVERT_APIVERSION:
            raise SchemaValidateError(
                "model_type is required unless config uses apiversion modelslim_convert",
                action="Please pass --model_type, or use a modelslim_convert config.",
            )

        if apiversion == CONVERT_APIVERSION:
            if self.quant_config_export_infra is not None:
                self.quant_config_export_infra.export_quant_config(quant_task, model_type or "convert", save_path)
            get_logger().info("Loaded quant task %s.", apiversion)
            get_logger().info("===========CONVERT WEIGHTS===========")
            WeightConvertApplication(task_factory=self._quant_task_factory).execute_task(
                task=quant_task,
                model_path=model_path,
                save_path=save_path,
                device=device_type,
                device_indices=device_index,
            )
            get_logger().info("===========SUCCESS===========")
            return

        self._check_model_type(model_type, apiversion)

        get_logger().info("===========ANALYSE MODEL===========")
        model_adapter = self.model_factory.create(model_type, model_path, trust_remote_code)
        get_logger().info("Using model adapter %s.", model_adapter.__class__.__name__)

        _check_model_type_transformers(model_adapter, apiversion)
        apply_model_adapter_spec(
            self.model_factory,
            model_adapter,
            model_type,
            quant_task.config.spec,
        )

        if self.quant_config_export_infra is not None:
            self.quant_config_export_infra.export_quant_config(quant_task, model_type or "convert", save_path)
        get_logger().info("Loaded quant task %s.", apiversion)

        get_logger().info("===========QUANTIZE MODEL===========")
        self._dispatcher.execute_task(
            task=quant_task,
            model_adapter=model_adapter,
            save_path=save_path,
            device=device_type,
            device_indices=device_index,
        )
        get_logger().info("===========SUCCESS===========")

    @staticmethod
    def _check_model_type(model_type: Optional[str], apiversion: str) -> None:
        """按 apiversion 委托给对应 Application 的 model_type 校验。"""
        if apiversion == "multimodal_vlm_modelslim_v1":
            VlmQuantApplication.check_model_type(model_type)
        elif apiversion == "multimodal_sd_modelslim_v1":
            SdQuantApplication.check_model_type(model_type)
