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

import re
from enum import Enum
from pathlib import Path
from typing import List, Optional, Tuple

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
from msmodelslim.app.quant.quant_config_export_infra import QuantConfigExportInfra
from msmodelslim.app.quant.vlm_quant.dataset_loader_infra import (
    DatasetLoaderInfra as VLMDatasetLoaderInfra,
)
from msmodelslim.app.weight_convert.application import WeightConvertApplication
from msmodelslim.core.const import DeviceType, QuantType
from msmodelslim.core.context.interface import IContextFactory
from msmodelslim.core.task.convert.task import ConvertQuantTask
from msmodelslim.core.task.practice.config import Metadata, PracticeConfig, ScenarioTagMatch
from msmodelslim.core.task.practice.factory import PracticeFactory
from msmodelslim.core.task.practice.task import PracticeTask
from msmodelslim.core.task.quant.interface import IQuantTask, IQuantTaskFactory
from msmodelslim.model import IModel, IModelFactory
from msmodelslim.utils.exception import SchemaValidateError, ToDoError, UnsupportedError
from msmodelslim.utils.exception_decorator import exception_catcher
from msmodelslim.utils.logging import get_logger, logger_setter
from msmodelslim.utils.validation.conversion import convert_to_writable_dir
from .model_info_interface import ModelInfoInterface
from .practice_manager_infra import PracticeManagerInfra

DEFAULT_PEDIGREE = "default"
DEFAULT_QUANT_TYPE = QuantType.W8A8


class TipsType(str, Enum):
    """
    Q1_C0_B0:
    含义解读：
    Q：量化方式是否指定 Q1-指定；Q0-未指定
    C：量化方式是否更改 C1-更改；C0-未更改
    B：是否是最佳实践  B1-是最佳实践；B0-非最佳实践
    """

    Q0C0B0 = "Q0_C0_B0"  # 未指定量化方式，未更改量化方式，非最佳实践，未指定量化方式场景不存在量化方式变更场景
    Q0C0B1 = "Q0_C0_B1"  # 未指定量化方式，未更改量化方式，是最佳实践，未指定量化方式场景不存在量化方式变更场景
    Q1C0B0 = "Q1_C0_B0"  # 已指定量化方式，未更改量化方式，非最佳实践
    Q1C0B1 = "Q1_C0_B1"  # 已指定量化方式，未更改量化方式，是最佳实践
    Q1C1B0 = "Q1_C1_B0"  # 已指定量化方式，已更改量化方式，非最佳实践
    Q1C1B1 = "Q1_C1_B1"  # 已指定量化方式，已更改量化方式，是最佳实践


def _build_quant_tips(tips_type: TipsType, model_type: str, quant_type: QuantType, config_id: str) -> str:
    """
    Args:
        tips_type: 提示类型
        model_type:模型类型
        quant_type:量化方式
        config_id:最佳实践文件config_id

    Returns: 提示词
    """

    if tips_type == TipsType.Q0C0B0:
        return (
            f"No quant_type or config_path provided. Default quant_type:{DEFAULT_QUANT_TYPE} will be used."
            f"The default practice:{config_id} for {DEFAULT_QUANT_TYPE} will be used."
        )
    elif tips_type == TipsType.Q0C0B1:
        return (
            f"No quant_type or config_path provided. Default quant_type:{DEFAULT_QUANT_TYPE} will be used."
            f"The best practice:{config_id} for {DEFAULT_QUANT_TYPE} will be used."
        )
    elif tips_type == TipsType.Q1C0B0:
        return (
            f"No best practice found for model_type={model_type} and quant_type={quant_type}. "
            f"The default practice:{config_id} for {quant_type} will be used."
        )
    elif tips_type == TipsType.Q1C0B1:
        return ""
    elif tips_type == TipsType.Q1C1B0:
        return (
            f"No best practice found for model_type={model_type} and quant_type={quant_type}. "
            f"The default practice:{config_id} for {DEFAULT_QUANT_TYPE} will be used."
        )
    elif tips_type == TipsType.Q1C1B1:
        return (
            f"No best practice found for model_type={model_type} and quant_type={quant_type}. "
            f"The best practice:{config_id} for {DEFAULT_QUANT_TYPE} will be used."
        )
    else:
        raise UnsupportedError("Get best practice error", action="Please use the correct msmodelslim version.")


@logger_setter('msmodelslim.app.quant.one_click_quant')
class OneClickQuantApplication:
    """最佳实践库入口。

    按 pedigree / quant_type / tag 匹配实践，经 PracticeFactory 生成任务后
    由 QuantDispatcher 或 WeightConvertApplication 执行。
    文件路径配置由 ModelQuantApplication 负责。
    """

    def __init__(
        self,
        practice_manager: PracticeManagerInfra,
        model_factory: IModelFactory,
        practice_factory: PracticeFactory,
        quant_task_factory: IQuantTaskFactory,
        dataset_loader: LLMDatasetLoaderInfra,
        context_factory: IContextFactory,
        vlm_dataset_loader: VLMDatasetLoaderInfra,
        debug_info_persistence: Optional[KeyInfoPersistenceInfra] = None,
        quant_config_export_infra: Optional[QuantConfigExportInfra] = None,
    ):
        owner = self.__class__.__name__
        self.practice_manager = require_injected("practice_manager", practice_manager, owner, PracticeManagerInfra)
        self.model_factory = require_injected("model_factory", model_factory, owner, IModelFactory)
        self._practice_factory = require_injected("practice_factory", practice_factory, owner, PracticeFactory)
        self._quant_task_factory = require_injected("quant_task_factory", quant_task_factory, owner, IQuantTaskFactory)
        self.quant_config_export_infra = quant_config_export_infra
        self._dispatcher = QuantDispatcher(
            dataset_loader=require_injected("dataset_loader", dataset_loader, owner, LLMDatasetLoaderInfra),
            context_factory=require_injected("context_factory", context_factory, owner, IContextFactory),
            vlm_dataset_loader=require_injected("vlm_dataset_loader", vlm_dataset_loader, owner, VLMDatasetLoaderInfra),
            task_factory=self._quant_task_factory,
            debug_info_persistence=debug_info_persistence,
        )

    @staticmethod
    def check_config(
        metadata: Metadata,
        model_type: str,
        quant_type: QuantType,
        scenario_tags: Optional[List[str]] = None,
        is_default=False,
    ) -> ScenarioTagMatch:
        label = metadata.label
        # Parse quant_type parameters
        match_result = re.match(r'^w(\d+)a(\d+)((?:c8|f[48])?)(s?)$', quant_type.value)
        if not match_result:
            raise ValueError(f"Invalid quant_type format: {quant_type.value}")
        w_bit = int(match_result.group(1))
        a_bit = int(match_result.group(2))
        suffix = match_result.group(3) or ''
        fa_bit = {'f4': 4, 'f8': 8}.get(suffix)
        is_sparse = bool(match_result.group(4))

        # Check if the label matches the quantization parameters
        if label.get('w_bit') != w_bit:
            return ScenarioTagMatch.NO_MATCH
        if label.get('a_bit') != a_bit:
            return ScenarioTagMatch.NO_MATCH
        if is_sparse ^ label.get('is_sparse', False):
            return ScenarioTagMatch.NO_MATCH
        if (suffix == 'c8') ^ label.get('kv_cache', False):
            return ScenarioTagMatch.NO_MATCH

        # FA3 精度匹配：fa_bit 精确匹配，若无 fa_bit 则 fa_quant=True 默认 8bit
        label_fa_bit = label.get('fa_bit')
        if label_fa_bit is None:
            label_fa_bit = 8 if label.get('fa_quant', False) else None
        if fa_bit != label_fa_bit:
            return ScenarioTagMatch.NO_MATCH
        if is_default:
            return ScenarioTagMatch.MATCH

        verified_model_types = getattr(metadata, 'verified_model_types', None)
        if verified_model_types:
            if model_type in verified_model_types:
                return ScenarioTagMatch.MATCH
            return ScenarioTagMatch.NO_MATCH

        return metadata.matches_scenario_tags(model_type, scenario_tags)

    def get_best_practice(
        self,
        model_adapter: IModel,
        quant_type: Optional[QuantType] = None,
        tag: Optional[List[str]] = None,
    ) -> PracticeConfig:
        """
        获取最佳实践匹配规则如下：
        未指定 quant_type，将 quant_type 置为默认 quant_type，然后按下列优先级处理；
        指定 quant_type 时优先级从高到低：
        当前 pedigree + 指定 quant_type > 默认 pedigree + 指定 quant_type
        > 当前 pedigree + 默认 quant_type > 默认 pedigree + 默认 quant_type

        文件路径配置由 ModelQuantApplication 负责。
        """
        if not isinstance(model_adapter, ModelInfoInterface):
            raise ToDoError(
                f"Model adapter {model_adapter.__class__.__name__} does NOT implement ModelInfoInterface",
                action="Please implement ModelInfoInterface to support get best practice.",
            )

        model_type = model_adapter.get_model_type()
        model_pedigree = model_adapter.get_model_pedigree()

        # Handle unknown model
        if model_pedigree not in self.practice_manager:
            raise ToDoError(
                f"model_pedigree {model_pedigree} does NOT exist",
                action=f"Maybe you need change model_pedigree of model_adapter "
                f"or add {model_pedigree} in lab_practice.",
            )

        (metadata, raw_dict), tips = self.get_config(model_pedigree, model_type, quant_type, tag)

        if tips != "":
            user_input = input(tips + "(Enter y to continue, otherwise it will exit): ").strip().lower()[:3]
            if user_input != 'y':
                raise UnsupportedError(
                    f"No best practice found for model_type={model_type} and quant_type={quant_type}",
                    action="You can specify the quantization configuration through config_path or change quant_type.",
                )
        # 自动匹配场景：选中后立即做全量强校验（metadata + spec 一次报全，先于权重加载）
        config = PracticeConfig.model_validate(raw_dict)
        # spec.model_adapter 与 spec 其他字段一起在权重加载前完成校验
        apply_model_adapter_spec(
            self.model_factory,
            model_adapter,
            model_type,
            config.spec,
        )
        return config

    def get_config(
        self,
        model_pedigree: str,
        model_type: str,
        quant_type: Optional[QuantType] = None,
        tag: Optional[List[str]] = None,
    ) -> Tuple[Tuple[Metadata, dict], str]:
        has_quant_type = quant_type is not None
        use_quant_type = quant_type if quant_type is not None else DEFAULT_QUANT_TYPE
        standby_configs: List[Tuple[Metadata, dict]] = []
        is_default = model_pedigree == DEFAULT_PEDIGREE

        def _check(
            metadata: Metadata, model_type: str, qt: QuantType, tag: Optional[List[str]] = None, is_default=False
        ):
            return self.check_config(metadata, model_type, qt, tag, is_default)

        def _build_return(metadata: Metadata, raw_dict: dict, tips_type: TipsType, qt: QuantType):
            tips = _build_quant_tips(tips_type, model_type, quant_type, metadata.config_id)
            return (metadata, raw_dict), tips

        # 场景1：【指定量化方式】在模型适配器的最佳实践目录搜索指定量化类型的最佳实践
        for metadata, raw_dict in self.practice_manager.iter_config(model_pedigree):
            result = _check(metadata, model_type, use_quant_type, tag, is_default)
            if result == ScenarioTagMatch.NO_MATCH:
                continue
            if result == ScenarioTagMatch.STANDBY:
                standby_configs.append((metadata, raw_dict))
                continue
            # 默认模型适配器（未知模型）
            if has_quant_type:
                tips_type = TipsType.Q1C0B0 if model_pedigree == DEFAULT_PEDIGREE else TipsType.Q1C0B1
            else:
                tips_type = TipsType.Q0C0B0 if model_pedigree == DEFAULT_PEDIGREE else TipsType.Q0C0B1
            return _build_return(metadata, raw_dict, tips_type, use_quant_type)

        if standby_configs:
            metadata, raw_dict = standby_configs[0]
            tips = (
                f"No config verified for tags {tag}, including device_type and inference_engine. "
                f"Using standby config: {metadata.config_id}. "
            )
            return (metadata, raw_dict), tips

        # 场景2：【指定量化方式】在最佳实践的default目录搜索指定量化类型的最佳实践
        if model_pedigree != DEFAULT_PEDIGREE:
            for metadata, raw_dict in self.practice_manager.iter_config(DEFAULT_PEDIGREE):
                result = _check(metadata, model_type, use_quant_type, tag, is_default=True)
                if result == ScenarioTagMatch.NO_MATCH:
                    continue
                tips_type = TipsType.Q1C0B0 if has_quant_type else TipsType.Q0C0B0
                return _build_return(metadata, raw_dict, tips_type, use_quant_type)

        if use_quant_type == DEFAULT_QUANT_TYPE or not has_quant_type:
            raise UnsupportedError("Get best practice error", action="Please use the correct msmodelslim version.")

        # 场景3：【默认量化方式】在模型适配器的最佳实践目录搜索默认量化类型的最佳实践
        for metadata, raw_dict in self.practice_manager.iter_config(model_pedigree):
            result = _check(metadata, model_type, DEFAULT_QUANT_TYPE, tag, is_default)
            if result == ScenarioTagMatch.NO_MATCH:
                continue
            if result == ScenarioTagMatch.STANDBY:
                standby_configs.append((metadata, raw_dict))
                continue
            tips_type = TipsType.Q1C1B0 if model_pedigree == DEFAULT_PEDIGREE else TipsType.Q1C1B1
            return _build_return(metadata, raw_dict, tips_type, DEFAULT_QUANT_TYPE)

        if standby_configs:
            metadata, raw_dict = standby_configs[0]
            tips = (
                f"No config verified for tags {tag}, including device_type and inference_engine. "
                f"Using standby config: {metadata.config_id}. "
            )
            return (metadata, raw_dict), tips

        # 场景4：【默认量化方式】在最佳实践的default目录搜索默认量化类型的最佳实践
        if model_pedigree != DEFAULT_PEDIGREE:
            for metadata, raw_dict in self.practice_manager.iter_config(DEFAULT_PEDIGREE):
                result = _check(metadata, model_type, DEFAULT_QUANT_TYPE, tag, is_default=True)
                if result == ScenarioTagMatch.NO_MATCH:
                    continue
                return _build_return(metadata, raw_dict, TipsType.Q1C1B0, DEFAULT_QUANT_TYPE)

        raise UnsupportedError("Get best practice error", action="Please use the correct msmodelslim version.")

    @exception_catcher
    def quant(
        self,
        model_type: Optional[str],
        model_path: str,
        save_path: str,
        device_type: DeviceType = DeviceType.NPU,
        device_index: Optional[List[int]] = None,
        quant_type: Optional[QuantType] = None,
        trust_remote_code: bool = False,
        tag: Optional[List[str]] = None,
    ):
        """一键量化：从最佳实践库选配置并执行。"""
        if tag is not None and isinstance(tag, list) and len(tag) == 0:
            tag = None

        run_quant_entry_precheck(
            model_type=model_type,
            model_path=model_path,
            save_path=save_path,
            device_type=device_type,
            device_index=device_index,
            quant_type=quant_type,
            trust_remote_code=trust_remote_code,
            tag=tag,
            require_model_type=True,
            require_config_path=False,
        )
        model_path = Path(model_path).resolve()
        save_path = Path(convert_to_writable_dir(save_path))
        log_entry_params(
            model_type,
            model_path,
            save_path,
            device_type,
            device_index,
            quant_type=quant_type,
            trust_remote_code=trust_remote_code,
            tag=tag,
        )
        self._quant(
            model_type,
            model_path,
            save_path,
            device_type,
            device_index,
            quant_type,
            trust_remote_code,
            tag,
        )

    def _quant(
        self,
        model_type: Optional[str],
        model_path: Path,
        save_path: Path,
        device_type: DeviceType = DeviceType.NPU,
        device_index: Optional[List[int]] = None,
        quant_type: Optional[QuantType] = None,
        trust_remote_code: bool = False,
        tag: Optional[List[str]] = None,
    ):
        get_logger().info("===========ANALYSE MODEL===========")
        model_adapter = self.model_factory.create(model_type, model_path, trust_remote_code)
        get_logger().info("Using model adapter %s.", model_adapter.__class__.__name__)

        get_logger().info("===========GET BEST PRACTICE===========")
        practice_config = self.get_best_practice(
            model_adapter=model_adapter,
            quant_type=quant_type,
            tag=tag,
        )
        practice_task = self._practice_factory.create(practice_config)
        require_supported_apiversion(practice_task.config.apiversion)
        export_model_type = model_type or "unknown"
        if self.quant_config_export_infra is not None:
            self.quant_config_export_infra.export_quant_config(practice_task.quant_task, export_model_type, save_path)

        get_logger().info("Get best practice %s success.", practice_config.metadata.config_id)

        get_logger().info("===========QUANTIZE MODEL===========")
        self._execute(
            practice_task,
            model_adapter,
            model_type,
            model_path,
            save_path,
            device_type,
            device_index,
        )
        get_logger().info("===========SUCCESS===========")

    def _execute(
        self,
        practice_task: PracticeTask,
        model_adapter: IModel,
        model_type: Optional[str],
        model_path: Path,
        save_path: Path,
        device_type: DeviceType,
        device_index: Optional[List[int]],
    ):
        practice_config = practice_task.config
        quant_task: IQuantTask = practice_task.quant_task
        if practice_config.apiversion == CONVERT_APIVERSION:
            get_logger().info("===========CONVERT WEIGHTS===========")
            if not isinstance(quant_task, ConvertQuantTask):
                raise SchemaValidateError(
                    f"modelslim_convert practice expects ConvertQuantTask, got {type(quant_task).__name__}",
                    action="Please check the modelslim_convert task plugin registration.",
                )
            WeightConvertApplication(task_factory=self._quant_task_factory).execute_task(
                task=quant_task,
                model_path=model_path,
                save_path=save_path,
                device=device_type,
                device_indices=device_index,
            )
            return
        self._dispatcher.execute_task(
            task=quant_task,
            model_adapter=model_adapter,
            save_path=save_path,
            device=device_type,
            device_indices=device_index,
        )
