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
from typing import Any, List, Literal, Optional, Tuple

import torch

from msmodelslim.app.quant.common import (
    adapt_processor_for_runner,
    apply_model_adapter_spec,
    create_quant_task_from_path,
    log_entry_params,
    require_injected,
    run_quant_entry_precheck,
)
from msmodelslim.app.quant.vlm_quant.dataset_loader_infra import (
    DatasetLoaderInfra,
    VlmCalibSample,
)
from msmodelslim.app.quant.model_quant.key_info_persistence_infra import KeyInfoPersistenceInfra
from msmodelslim.app.quant.quant_config_export_infra import QuantConfigExportInfra
from msmodelslim.app.quant.quant_config_load_infra import QuantConfigLoadInfra
from msmodelslim.core.const import DeviceType, RunnerType
from msmodelslim.core.context import ContextManager, IContextFactory
from msmodelslim.app.quant.common.quant_summary import (
    FAQuantSummary,
    KVQuantSummary,
    LinearQuantSummary,
    QuantSummaryHook,
    summary_state,
)
from msmodelslim.core.devkit.summary import BaseSummary, TimeSummary, finish_summaries
from msmodelslim.core.runner.dp_layer_wise_runner import DPLayerWiseRunner
from msmodelslim.core.runner.layer_wise_runner import LayerWiseRunner
from msmodelslim.core.runner.optional_interface import LayerWiseOffloadOptionalInterface
from msmodelslim.core.runner.pipeline_interface import PipelineInterface
from msmodelslim.core.task.quant.interface import IQuantTaskFactory
from msmodelslim.core.task.quant.vlm.config import MultimodalVLMModelslimV1QuantConfig
from msmodelslim.core.task.quant.vlm.task import VlmQuantTask
from msmodelslim.model import IModel, IModelFactory
from msmodelslim.utils.exception import InvalidDatasetError, SchemaValidateError, ToDoError, UnsupportedError
from msmodelslim.utils.exception_decorator import exception_catcher
from msmodelslim.utils.logging import get_logger, logger_setter
from msmodelslim.utils.seed import seed_all
from msmodelslim.utils.validation.conversion import convert_to_writable_dir


@logger_setter("msmodelslim.app.quant.vlm_quant")
class VlmQuantApplication:
    """VLM 量化独立入口。

    对外阶段::

        prepare_runtime → load_dataset → prepare_save_path → run_main_stage → save_debug_info
    """

    def __init__(
        self,
        dataset_loader: DatasetLoaderInfra,
        context_factory: IContextFactory,
        task_factory: IQuantTaskFactory,
        model_factory: Optional[IModelFactory] = None,
        quant_config_export_infra: Optional[QuantConfigExportInfra] = None,
        quant_config_load_infra: Optional[QuantConfigLoadInfra] = None,
        debug_info_persistence: Optional[KeyInfoPersistenceInfra] = None,
        **kwargs,
    ):
        owner = self.__class__.__name__
        self.dataset_loader = require_injected("dataset_loader", dataset_loader, owner, DatasetLoaderInfra)
        self.context_factory = require_injected("context_factory", context_factory, owner, IContextFactory)
        self._task_factory = require_injected("task_factory", task_factory, owner, IQuantTaskFactory)
        self.model_factory = model_factory
        self.quant_config_export_infra = quant_config_export_infra
        self.quant_config_load_infra = quant_config_load_infra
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
        if not isinstance(task, VlmQuantTask):
            raise SchemaValidateError(
                f"{self.__class__.__name__} expects VlmQuantTask, got {type(task).__name__}",
                action="Please use the matching config or entry.",
            )
        if self.quant_config_export_infra is not None:
            self.quant_config_export_infra.export_quant_config(task, model_type, save_path)

        self.check_model_type(model_type)

        get_logger().info("===========ANALYSE MODEL===========")
        model_adapter = self.create_model_adapter(model_type, model_path, trust_remote_code)
        apply_model_adapter_spec(self.model_factory, model_adapter, model_type, task.config.spec)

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
        task: VlmQuantTask,
        model_adapter: PipelineInterface,
        save_path: Optional[Path] = None,
        device: DeviceType = DeviceType.NPU,
        device_indices: Optional[List[int]] = None,
    ) -> None:
        quant_config = task.config
        self.prepare_runtime(device, device_indices=device_indices)

        get_logger().info("==========QUANTIZATION: Prepare Dataset==========")
        dataset = self.load_dataset(quant_config)

        get_logger().info("==========QUANTIZATION: Prepare Persistence==========")
        process_cfgs = self.prepare_save_path(save_path, quant_config)

        runner_type = self.choose_runner_type(quant_config, model_adapter, device_indices)
        ctx = self.context_factory.create(is_distributed=(runner_type == RunnerType.DP_LAYER_WISE))
        with ContextManager(ctx=ctx):
            get_logger().info("==========QUANTIZATION: Run Quantization==========")
            summaries = self.run_main_stage(
                model_adapter=model_adapter,
                process_cfgs=process_cfgs,
                dataset=dataset,
                runner_type=runner_type,
                device=device,
                device_indices=device_indices,
                context=ctx,
            )
            finish_summaries(summaries, summary_state(ctx), title="QUANTIZATION SUMMARY")
        get_logger().info("==========QUANTIZATION: END==========")
        if self.debug_info_persistence is not None:
            get_logger().info("==========SAVE CONTEXT DEBUG INFO==========")
            self.save_debug_info(ctx)

    def prepare_runtime(
        self,
        device: DeviceType = DeviceType.NPU,
        device_indices: Optional[List[int]] = None,
    ) -> None:
        # torch_npu 首次运行期调用会 _lazy_init() 默认设备(NPU:0)，
        # seed_all 内部的 manual_seed_all 就是这条调用，先绑到目标卡。
        if device == DeviceType.NPU and device_indices:
            torch.npu.set_device(f"npu:{device_indices[0]}")
        seed_all(seed=42, mode=True)
        if device == DeviceType.NPU:
            torch.npu.set_compile_mode(jit_compile=False)

    def load_dataset(self, quant_config: MultimodalVLMModelslimV1QuantConfig) -> List[Any]:
        """加载并校验多模态校准样本。"""
        dataset_path = quant_config.spec.dataset
        self.dataset_loader.default_text = quant_config.spec.default_text
        dataset = self.dataset_loader.get_dataset_by_name(dataset_path)
        self.validate_loaded_samples_text(dataset)
        get_logger().info("Prepared dataset from %s successfully", dataset_path)
        return dataset

    def validate_loaded_samples_text(self, dataset: List[Any]) -> None:
        for sample in dataset:
            if isinstance(sample, VlmCalibSample):
                text = sample.text
            elif isinstance(sample, dict):
                text = sample.get("text")
            else:
                text = getattr(sample, "text", None)
            if text is None or (isinstance(text, str) and not text.strip()):
                raise InvalidDatasetError(
                    "text data is missing",
                    action="Provide non-empty text in calibration samples.",
                )

    def prepare_save_path(
        self,
        save_path: Optional[Path],
        quant_config: MultimodalVLMModelslimV1QuantConfig,
    ) -> list:
        """设置 save 目录，返回 process + save 配置列表。"""
        final_process_cfg = quant_config.spec.process.copy()
        if save_path is not None:
            for save_cfg in quant_config.spec.save:
                save_cfg.set_save_directory(save_path)
            final_process_cfg += quant_config.spec.save
            get_logger().info("Prepared persistence to %s successfully", save_path)
        return final_process_cfg

    def choose_runner_type(
        self,
        quant_config: MultimodalVLMModelslimV1QuantConfig,
        model_adapter: PipelineInterface,
        device_indices: Optional[List[int]] = None,
    ) -> Literal[RunnerType.LAYER_WISE, RunnerType.DP_LAYER_WISE]:
        if quant_config.spec.runner == RunnerType.MODEL_WISE:
            get_logger().warning(
                "Model-wise runner is not supported for %s; falling back to layer-wise.",
                self.__class__.__name__,
            )
            return RunnerType.LAYER_WISE
        if quant_config.spec.runner == RunnerType.LAYER_WISE:
            get_logger().info("Layer-wise runner detected, using layer-wise pipeline.")
            return RunnerType.LAYER_WISE
        if quant_config.spec.runner == RunnerType.DP_LAYER_WISE:
            get_logger().info("Distributed layer-wise runner detected, using distributed layer-wise pipeline.")
            return RunnerType.DP_LAYER_WISE
        if quant_config.spec.runner == RunnerType.AUTO and device_indices is not None and len(device_indices) > 1:
            get_logger().info("Multi-device configuration detected, using distributed layer-wise pipeline.")
            return RunnerType.DP_LAYER_WISE
        get_logger().info("Runner type not detected, defaulting to layer-wise pipeline (recommended for VLM).")
        return RunnerType.LAYER_WISE

    def resolve_offload_device(self, model_adapter: PipelineInterface) -> str:
        offload_device = "cpu"
        if isinstance(model_adapter, LayerWiseOffloadOptionalInterface):
            preferred_offload = model_adapter.get_layer_wise_offload_device()
            if isinstance(preferred_offload, str) and preferred_offload:
                if preferred_offload in ("cpu", "meta"):
                    offload_device = preferred_offload
                else:
                    get_logger().warning(
                        "Invalid offload device %s from model adapter, fallback to 'cpu'. Supported: ['cpu', 'meta'].",
                        preferred_offload,
                    )
        return offload_device

    def create_runner(self, runner_type: RunnerType, model_adapter: PipelineInterface, offload_device: str):
        if runner_type == RunnerType.DP_LAYER_WISE:
            return DPLayerWiseRunner(adapter=model_adapter, offload_device=offload_device)
        if runner_type == RunnerType.LAYER_WISE:
            return LayerWiseRunner(adapter=model_adapter, offload_device=offload_device)
        raise UnsupportedError(
            f"Invalid runner type for {self.__class__.__name__}: {runner_type}",
            action="Please use RunnerType.LAYER_WISE or RunnerType.DP_LAYER_WISE",
        )

    def run_main_stage(
        self,
        model_adapter: PipelineInterface,
        process_cfgs: list,
        dataset: List[Any],
        runner_type: RunnerType,
        device: DeviceType = DeviceType.NPU,
        device_indices: Optional[List[int]] = None,
        context=None,
    ) -> Tuple[BaseSummary, ...]:
        offload_device = self.resolve_offload_device(model_adapter)
        runner = self.create_runner(runner_type, model_adapter, offload_device)
        get_logger().info("Created runner %s successfully", type(runner).__name__)
        for process_cfg in process_cfgs:
            runner.add_processor(processor_cfg=adapt_processor_for_runner(process_cfg, runner_type))
        hook = QuantSummaryHook(
            context,
            model_path=model_adapter.model_path,
            linear=LinearQuantSummary(),
            fa=FAQuantSummary(),
            kv=KVQuantSummary(),
            time=TimeSummary(unit="layer", label="quant", unit_plural="layers"),
        )
        runner.add_hook(hook)
        runner.run(
            calib_data=dataset,
            device=device,
            device_indices=device_indices,
        )
        return hook.summaries

    def save_debug_info(self, ctx) -> None:
        if self.debug_info_persistence is None:
            return
        try:
            self.debug_info_persistence.save_from_context(ctx=ctx)
        except Exception as e:
            get_logger().warning("Failed to save debug info: %s", e)

    @staticmethod
    def check_model_type(model_type: Optional[str]) -> None:
        """拒绝用通用 transformers 入口做 VLM 量化。"""
        if model_type == "transformers":
            raise UnsupportedError(
                "VLM quantization is not supported for model_type transformers",
                action="Please use a dedicated model_type for multimodal models",
            )

    def create_model_adapter(
        self,
        model_type: Optional[str],
        model_path: Path,
        trust_remote_code: bool,
    ) -> IModel:
        if self.model_factory is None:
            raise ToDoError(
                "model_factory is required",
                action="Please inject model_factory when constructing this Application.",
            )
        model_adapter = self.model_factory.create(model_type, model_path, trust_remote_code)
        get_logger().info("Using model adapter %s.", model_adapter.__class__.__name__)
        return model_adapter
