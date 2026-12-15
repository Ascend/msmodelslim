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
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, Union

from msmodelslim.app.quant.common import require_injected
from msmodelslim.app.quant.llm_quant.dataset_loader_infra import (
    DatasetLoaderInfra as LLMDatasetLoaderInfra,
)
from msmodelslim.app.quant.model_quant.key_info_persistence_infra import KeyInfoPersistenceInfra
from msmodelslim.app.quant.v0_quant.v0_quant_interface import V0QuantInterface
from msmodelslim.app.quant.vlm_quant.dataset_loader_infra import (
    DatasetLoaderInfra as VLMDatasetLoaderInfra,
)
from msmodelslim.core.const import DeviceType
from msmodelslim.core.context.interface import IContextFactory
from msmodelslim.core.task.quant.interface import QUANT_TASK_PLUGIN_GROUP, IQuantTask, IQuantTaskFactory
from msmodelslim.utils.exception import ToDoError, UnsupportedError


def _app_llm():
    # 延迟加载：减轻启动成本（typed app 构造时才导入）
    from msmodelslim.app.quant.llm_quant.application import LLMQuantApplication

    return LLMQuantApplication


def _app_vlm():
    from msmodelslim.app.quant.vlm_quant.application import VlmQuantApplication

    return VlmQuantApplication


def _app_sd():
    from msmodelslim.app.quant.sd_quant.application import SdQuantApplication

    return SdQuantApplication


def _app_v0():
    from msmodelslim.app.quant.v0_quant.application import V0QuantApplication

    return V0QuantApplication


CONVERT_APIVERSION = "modelslim_convert"

# 量化执行应用注册表（不含 convert：由入口交 WeightConvertApplication）
APP_REGISTRY: Dict[str, Callable[[], Type]] = {
    "modelslim_v1": _app_llm,
    "multimodal_vlm_modelslim_v1": _app_vlm,
    "multimodal_sd_modelslim_v1": _app_sd,
    "modelslim_v0": _app_v0,
}


def require_supported_apiversion(apiversion: str) -> None:
    """入口解析 task 后调用：判断是否落在 convert 或量化 APP 支持范围。

    查找不到时抛与任务插件一致的 ``UnsupportedError``（不由 dispatcher 负责）。
    """
    if apiversion == CONVERT_APIVERSION or apiversion in APP_REGISTRY:
        return
    raise UnsupportedError(
        f"No plugin found for type '{apiversion}' in group '{QUANT_TASK_PLUGIN_GROUP}'.",
        action="Please install plugin before using.",
    )


class QuantDispatcher:
    """model_quant / one_click_quant 内部模块：按已校验的 apiversion 分发到量化 Application。

    用户侧查找不到由入口 ``require_supported_apiversion`` 报 ``UnsupportedError``；
    若仍进入本类且 ``APP_REGISTRY`` 无对应项，抛 ``ToDoError``（接线缺口）。
    convert 不进入本类。
    """

    def __init__(
        self,
        dataset_loader: LLMDatasetLoaderInfra,
        context_factory: IContextFactory,
        vlm_dataset_loader: VLMDatasetLoaderInfra,
        task_factory: IQuantTaskFactory,
        debug_info_persistence: Optional[KeyInfoPersistenceInfra] = None,
        **kwargs,
    ):
        owner = self.__class__.__name__
        self.dataset_loader = require_injected("dataset_loader", dataset_loader, owner, LLMDatasetLoaderInfra)
        self.context_factory = require_injected("context_factory", context_factory, owner, IContextFactory)
        self.vlm_dataset_loader = require_injected(
            "vlm_dataset_loader", vlm_dataset_loader, owner, VLMDatasetLoaderInfra
        )
        self.task_factory = require_injected("task_factory", task_factory, owner, IQuantTaskFactory)
        self.debug_info_persistence = debug_info_persistence
        self._app_cache: Dict[Tuple[str, int], Any] = {}

    def execute_task(
        self,
        task: IQuantTask,
        model_adapter: Any,
        save_path: Optional[Path] = None,
        device: DeviceType = DeviceType.NPU,
        device_indices: Optional[List[int]] = None,
    ) -> None:
        api_version = task.config.apiversion
        if api_version not in APP_REGISTRY:
            raise ToDoError(
                f"QuantDispatcher has no Application for apiversion={api_version!r}",
                action=f"Register it in APP_REGISTRY or route convert via WeightConvertApplication. "
                f"Supported: {sorted(APP_REGISTRY)}",
            )
        dataset_loader = self._dataset_loader_for_apiversion(api_version, model_adapter)
        cache_key = (api_version, id(dataset_loader))
        if cache_key not in self._app_cache:
            app_cls = APP_REGISTRY[api_version]()
            self._app_cache[cache_key] = app_cls(
                dataset_loader=dataset_loader,
                context_factory=self.context_factory,
                task_factory=self.task_factory,
                debug_info_persistence=self.debug_info_persistence,
            )
        app = self._app_cache[cache_key]
        app.execute_task(
            task=task,
            model_adapter=model_adapter,
            save_path=save_path,
            device=device,
            device_indices=device_indices,
        )

    def _dataset_loader_for_apiversion(
        self, apiversion: str, model_adapter: Any = None
    ) -> Union[LLMDatasetLoaderInfra, VLMDatasetLoaderInfra]:
        is_vlm_backend = apiversion in {
            "multimodal_vlm_modelslim_v1",
            "multimodal_sd_modelslim_v1",
        }
        needs_vlm_loader = (
            apiversion == "modelslim_v0"
            and isinstance(model_adapter, V0QuantInterface)
            and model_adapter.uses_image_calib()
        )
        if is_vlm_backend or needs_vlm_loader:
            return self.vlm_dataset_loader
        return self.dataset_loader
