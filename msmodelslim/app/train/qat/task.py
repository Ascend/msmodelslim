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
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import ConfigDict, Field, SerializeAsAny

from msmodelslim.app.train.proxy.task import TrainTaskConfig
from msmodelslim.app.train.qat.config import QATConfig
from msmodelslim.core.const import DeviceType
from msmodelslim.core.convert.config import ConvertConfig, ConvertRule, ModuleRule, ParallelConfig
from msmodelslim.core.convert.protocol import IIRTransformProcessor
from msmodelslim.core.convert.types import IRKind
from msmodelslim.core.quantization_algorithm.qat.config import (
    TRAIN_ALGORITHM_PLUGIN_GROUP,
    TrainAlgorithmConfig,
)
from msmodelslim.core.quantization_format.checkpoint_format.constants import STRUCTURE_FILE
from msmodelslim.core.quantization_format.registry import QuantFormatConfigList
from msmodelslim.core.train.config import TrainConfig
from msmodelslim.core.train.dataset.train_dataset_config import TrainDatasetConfig
from msmodelslim.utils.exception import SchemaValidateError
from msmodelslim.utils.plugin.plugin_utils import load_plugin_component_class
from msmodelslim.utils.security import json_safe_load


__all__ = [
    "QATConfig",
    "QATTask",
    "QATTaskConfig",
    "TrainConfig",
    "TrainDatasetConfig",
]

_PARETOQ_TENSOR_MAP = {
    "weight": "{module}.weight",
    "bias": "{module}.bias",
    "weight_clip_val": "{module}.weight_clip_val",
}

_DEPLOY_ACT_TO_IR = {
    "a8": IRKind.W4A8_DYNAMIC,
    "a4": IRKind.W4A4_DYNAMIC,
}

_SAVE_TYPE_TO_DST = {
    "ascend_v1": "ascendv1",
    "ascendv1": "ascendv1",
    "ascendv1_saver": "ascendv1",
    "huggingface": "huggingface",
    "hf": "huggingface",
    "compressed_tensors": "compressed_tensors",
}


class QATTaskConfig(TrainTaskConfig):
    """``type: qat`` 任务的强类型 YAML 配置。"""

    model_config = ConfigDict(extra="forbid")

    type: Literal["qat"] = Field(default="qat", description="训练范式，固定为 qat。")
    algorithm: List[SerializeAsAny[TrainAlgorithmConfig]] = Field(
        ...,
        min_length=1,
        description="训练算法列表，按 type 从 train_algorithm 插件组分发。",
    )
    dataset: TrainDatasetConfig = Field(..., description="训练数据集配置。")
    qat: QATConfig = Field(default_factory=QATConfig, description="QAT 专属训练参数。")
    train: TrainConfig = Field(default_factory=TrainConfig, description="通用训练参数。")
    save: QuantFormatConfigList = Field(default_factory=list, description="导出 / 保存格式列表。")


class QATTask:
    """父进程 deploy 蓝图：只注册 convert 边与组装 deploy 配置，不组装训练 hooks。"""

    def __init__(self, config: QATTaskConfig):
        self.config = config
        self.convert_processors: List[IIRTransformProcessor] = []

    @classmethod
    def build_task(cls, config: QATTaskConfig) -> "QATTask":
        """在 train 与 deploy 之前登记 convert 边，并返回父进程 deploy 蓝图。"""
        task = cls(config)
        task.register_convert()
        return task

    def register_convert(self) -> List[IIRTransformProcessor]:
        """从算法插件查询 convert 边，并注册到默认 ``IRRouter``。"""
        from msmodelslim.app.train.qat.qat_linear_algorithm import QATLinearAlgorithm
        from msmodelslim.core.convert.router import IRRouter

        processors: List[IIRTransformProcessor] = []
        for algo_cfg in self.config.algorithm:
            impl_cls = load_plugin_component_class(
                TRAIN_ALGORITHM_PLUGIN_GROUP,
                algo_cfg.type,
            )
            if not issubclass(impl_cls, QATLinearAlgorithm):
                raise SchemaValidateError(
                    f"Algorithm plugin '{algo_cfg.type}' must implement QATLinearAlgorithm (got {impl_cls!r})",
                    action="Please register a QATLinearAlgorithm plugin for this algorithm type.",
                )
            processors.extend(impl_cls.get_convert_processors())

        router = IRRouter.default()
        for proc in processors:
            router.register_processor(proc)
        self.convert_processors = processors
        return processors

    def build_convert_config(
        self,
        checkpoint_path: Union[str, Path],
        deploy_save_path: Union[str, Path],
        *,
        device: DeviceType = DeviceType.NPU,
        device_indices: Optional[List[int]] = None,
    ) -> ConvertConfig:
        """从 ``qat_checkpoint.json`` 组装 modelslim_convert 用的 ``ConvertConfig``。"""
        ckpt = Path(checkpoint_path)
        structure = ckpt / STRUCTURE_FILE
        payload = json_safe_load(str(structure))
        if not isinstance(payload, dict):
            raise SchemaValidateError(
                f"{STRUCTURE_FILE} root must be a mapping",
                action="Please re-export the QAT checkpoint with CheckpointSaverFormat.",
            )
        modules: Dict[str, Any] = payload.get("modules") or {}
        if not modules:
            raise SchemaValidateError(
                f"No ParetoQ modules found in {structure}",
                action="Please ensure training wrote qat_checkpoint.json with a non-empty modules map.",
            )

        module_rules: List[ModuleRule] = []
        convert_rules: List[ConvertRule] = []
        for module_name, meta in modules.items():
            if not isinstance(meta, dict):
                raise SchemaValidateError(
                    f"Invalid module meta for {module_name!r}: expected mapping",
                    action="Please check qat_checkpoint.json modules entries.",
                )
            deploy_act = str(meta.get("deploy_act") or "a8")
            target_ir = _DEPLOY_ACT_TO_IR.get(deploy_act)
            if target_ir is None:
                raise SchemaValidateError(
                    f"Unsupported deploy_act={deploy_act!r} for module {module_name!r}",
                    action="Please use deploy_act a8 or a4.",
                )
            defaults = {
                "w_bits": int(meta.get("w_bits", 4)),
                "deploy_act": deploy_act,
                "weight_layerwise": bool(meta.get("weight_layerwise", False)),
            }
            module_rules.append(
                ModuleRule(
                    match=module_name,
                    module_kind="linear",
                    source_format="qat_paretoq",
                    source_ir=IRKind.PARETOQ_FLOAT,
                    tensor_map=dict(_PARETOQ_TENSOR_MAP),
                    defaults=defaults,
                )
            )
            convert_rules.append(
                ConvertRule(
                    match=module_name,
                    target_ir=target_ir,
                    route=[IRKind.PARETOQ_FLOAT, target_ir],
                )
            )

        if device == DeviceType.CPU:
            effective_indices: List[int] = []
        else:
            effective_indices = list(device_indices) if device_indices else [0]

        return ConvertConfig(
            model_path=str(ckpt),
            save_path=str(deploy_save_path),
            dst_format=self._resolve_dst_format(),
            part_file_size=self._resolve_part_file_size(),
            module_rules=module_rules,
            convert_rules=convert_rules,
            parallel=ParallelConfig(device_indices=effective_indices),
        )

    def _resolve_dst_format(self) -> str:
        if not self.config.save:
            return "ascendv1"
        first = self.config.save[0]
        type_name = str(getattr(first, "type", None) or "ascendv1").lower()
        return _SAVE_TYPE_TO_DST.get(type_name, type_name.replace("_saver", ""))

    def _resolve_part_file_size(self) -> int:
        if not self.config.save:
            return 4
        first = self.config.save[0]
        size = getattr(first, "part_file_size", None)
        return int(size) if size is not None else 4
