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
from typing import Any, Dict, List, Literal, Optional, Tuple, Type

import torch

from msmodelslim.app.quant.common import (
    adapt_processor_for_runner,
    apply_model_adapter_spec,
    create_quant_task_from_path,
    log_entry_params,
    require_injected,
    run_quant_entry_precheck,
)
from msmodelslim.app.quant.llm_quant.dataset_loader_infra import DatasetLoaderInfra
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
from msmodelslim.core.devkit.save import QuantSaveProcessorConfig
from msmodelslim.core.devkit.summary import BaseSummary, TimeSummary, finish_summaries
from msmodelslim.core.quantization_algorithm.base import AutoProcessorConfig
from msmodelslim.core.quantization_format.base import QuantFormatConfig
from msmodelslim.core.runner.dp_layer_wise_runner import DPLayerWiseRunner
from msmodelslim.core.runner.layer_wise_runner import LayerWiseRunner
from msmodelslim.core.runner.pipeline_interface import PipelineInterface
from msmodelslim.core.runner.pipeline_parallel_runner import PPRunner
from msmodelslim.core.task.quant.interface import IQuantTaskFactory
from msmodelslim.core.task.quant.llm.config import ModelslimV1QuantConfig
from msmodelslim.core.task.quant.llm.task import LLMQuantTask
from msmodelslim.model import IModel, IModelFactory
from msmodelslim.utils.exception import SchemaValidateError, ToDoError, UnsupportedError
from msmodelslim.utils.exception_decorator import exception_catcher
from msmodelslim.utils.logging import get_logger, logger_setter
from msmodelslim.utils.seed import seed_all
from msmodelslim.utils.validation.conversion import convert_to_writable_dir
from msmodelslim.core.quantization_format.ascendV1_format.save import (
    AscendV1Config,
    MindIEFormatConfig,
)


@logger_setter("msmodelslim.app.quant.llm_quant")
class LLMQuantApplication:
    """LLM 量化独立入口（与 model_quant / one_click_quant 同级）。

    对外阶段（可单独调用）::

        prepare_runtime → prepare_save_path → run_prior_stages → run_main_stage → save_debug_info

    编排入口：``execute_task(task, ...)``；产品入口：``quant(...)``。
    """

    SAVE_FORMAT_PROCESSOR_ROUTING: Dict[str, Type[AutoProcessorConfig]] = {
        "ascendv1_saver": AscendV1Config,
        "mindie_format_saver": MindIEFormatConfig,
    }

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

    # ------------------------------------------------------------------
    # 产品入口 / 编排入口
    # ------------------------------------------------------------------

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
        """产品总入口：YAML + 模型参数 → 校验 → Task → ``execute_task``。"""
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
        if not isinstance(task, LLMQuantTask):
            raise SchemaValidateError(
                f"{self.__class__.__name__} expects LLMQuantTask, got {type(task).__name__}",
                action="Please use the matching config or entry.",
            )
        if self.quant_config_export_infra is not None:
            self.quant_config_export_infra.export_quant_config(task, model_type, save_path)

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
        task: LLMQuantTask,
        model_adapter: PipelineInterface,
        save_path: Optional[Path] = None,
        device: DeviceType = DeviceType.NPU,
        device_indices: Optional[List[int]] = None,
    ) -> None:
        """完整流水线编排（dispatcher / 编程式调用）。"""
        quant_config = task.config
        self.prepare_runtime(device, device_indices=device_indices)

        get_logger().info("==========QUANTIZATION: Prepare Persistence==========")
        self.prepare_save_path(save_path, quant_config)

        runner_type = self.choose_runner_type(quant_config, model_adapter, device_indices)
        ctx = self.context_factory.create(is_distributed=(runner_type == RunnerType.DP_LAYER_WISE))

        with ContextManager(ctx):
            if quant_config.spec.prior:
                get_logger().info("==========QUANTIZATION: Prior Stages==========")
                self.run_prior_stages(
                    task=task,
                    model_adapter=model_adapter,
                    runner_type=runner_type,
                    device=device,
                    device_indices=device_indices,
                )
            get_logger().info("==========QUANTIZATION: Run Quantization==========")
            summaries = self.run_main_stage(
                task=task,
                model_adapter=model_adapter,
                runner_type=runner_type,
                save_path=save_path,
                device=device,
                device_indices=device_indices,
                context=ctx,
            )
            finish_summaries(summaries, summary_state(ctx), title="QUANTIZATION SUMMARY")
        get_logger().info("==========QUANTIZATION: END==========")
        if self.debug_info_persistence is not None:
            get_logger().info("==========SAVE DEBUG INFO==========")
            self.save_debug_info(ctx)

    # ------------------------------------------------------------------
    # 各阶段（可独立调用）
    # ------------------------------------------------------------------

    def prepare_runtime(
        self,
        device: DeviceType = DeviceType.NPU,
        device_indices: Optional[List[int]] = None,
    ) -> None:
        """随机种子与设备运行时准备。

        torch_npu 首次运行期调用会 ``_lazy_init()`` 默认设备 (NPU:0)，
        ``seed_all`` 内部的 ``manual_seed_all`` 就是这条调用，先绑到目标卡。
        """
        if device == DeviceType.NPU and device_indices:
            torch.npu.set_device(f"npu:{device_indices[0]}")
        seed_all(seed=42, mode=True)
        if device == DeviceType.NPU:
            torch.npu.set_compile_mode(jit_compile=False)

    def prepare_save_path(
        self,
        save_path: Optional[Path],
        quant_config: ModelslimV1QuantConfig,
    ) -> None:
        """清理旧 safetensors，并为 save 配置写入目标目录。"""
        if save_path is None:
            return
        if save_path.exists():
            for item in save_path.iterdir():
                if item.is_file() and item.suffix == ".safetensors":
                    item.unlink()
            get_logger().info("Cleared safetensors under save_path: %s", save_path)
        for save_cfg in quant_config.spec.save:
            save_cfg.set_save_directory(save_path)
        get_logger().info("prepare Persistence to %s success", save_path)

    def load_dataset(self, dataset_name: str) -> Any:
        """按名称加载校准数据集。"""
        dataset = self.dataset_loader.get_dataset_by_name(dataset_name)
        get_logger().info("prepare dataset from %s success", dataset_name)
        return dataset

    def choose_runner_type(
        self,
        quant_config: ModelslimV1QuantConfig,
        model_adapter: PipelineInterface,
        device_indices: Optional[List[int]] = None,
    ) -> Literal[
        RunnerType.MODEL_WISE,
        RunnerType.LAYER_WISE,
        RunnerType.DP_LAYER_WISE,
    ]:
        """根据配置与设备列表选择 runner。"""
        if quant_config.spec.runner == RunnerType.MODEL_WISE:
            if device_indices is not None and len(device_indices) > 1:
                get_logger().warning(
                    "model_wise runner cannot honor specified devices; device indices %s will be ignored.",
                    device_indices,
                )
            get_logger().info("Model-wise runner detected, using model-wise pipeline.")
            return RunnerType.MODEL_WISE
        if quant_config.spec.runner == RunnerType.LAYER_WISE:
            get_logger().info("Layer-wise runner detected, using layer-wise pipeline.")
            return RunnerType.LAYER_WISE
        if quant_config.spec.runner == RunnerType.DP_LAYER_WISE:
            get_logger().info("Distributed layer-wise runner detected, using distributed layer-wise pipeline.")
            return RunnerType.DP_LAYER_WISE
        if quant_config.spec.runner == RunnerType.AUTO and device_indices is not None and len(device_indices) > 1:
            get_logger().info("multi device configuration detected, using distributed layer-wise pipeline.")
            return RunnerType.DP_LAYER_WISE
        get_logger().info("Runner type not detected, using layer-wise pipeline.")
        return RunnerType.LAYER_WISE

    def create_runner(self, runner_type: RunnerType, model_adapter: PipelineInterface):
        """按 runner 类型构造执行器。"""
        if runner_type == RunnerType.MODEL_WISE:
            return PPRunner(adapter=model_adapter)
        if runner_type == RunnerType.LAYER_WISE:
            return LayerWiseRunner(adapter=model_adapter)
        if runner_type == RunnerType.DP_LAYER_WISE:
            return DPLayerWiseRunner(adapter=model_adapter)
        raise UnsupportedError(
            "Invalid runner type",
            action="Please use RunnerType.MODEL_WISE, LAYER_WISE or DP_LAYER_WISE",
        )

    def build_save_processor_config(
        self,
        format_cfg: QuantFormatConfig,
        save_path: Optional[Path] = None,
    ) -> AutoProcessorConfig:
        """将 format 配置转为 save processor 配置。"""
        processor_cls = self.SAVE_FORMAT_PROCESSOR_ROUTING.get(format_cfg.type)
        if processor_cls is None:
            proc = QuantSaveProcessorConfig(type="saver", format=format_cfg)
            if save_path is not None:
                proc.set_save_directory(str(save_path))
            return proc
        proc = processor_cls.model_validate(format_cfg.model_dump(mode="python"))
        if save_path is not None:
            proc.set_save_directory(str(save_path))
        return proc

    def run_prior_stages(
        self,
        task: LLMQuantTask,
        model_adapter: PipelineInterface,
        runner_type: RunnerType,
        device: DeviceType = DeviceType.NPU,
        device_indices: Optional[List[int]] = None,
    ) -> None:
        """前置阶段：每阶段独立 process + dataset，结果写入 context。"""
        quant_config = task.config
        for idx, prior_stage in enumerate(quant_config.spec.prior):
            get_logger().info("Prior stage %s/%s", idx + 1, len(quant_config.spec.prior))
            prior_dataset_name = prior_stage.dataset if prior_stage.dataset else quant_config.spec.dataset
            if prior_stage.dataset:
                get_logger().info("Prior stage dataset specified, using dataset: %s", prior_dataset_name)
            else:
                get_logger().info("Prior stage dataset not provided, fallback to spec.dataset: %s", prior_dataset_name)
            prior_dataset = self.load_dataset(prior_dataset_name)
            runner = self.create_runner(runner_type, model_adapter)
            for process_cfg in prior_stage.process:
                runner.add_processor(processor_cfg=adapt_processor_for_runner(process_cfg, runner_type))
            runner.run(calib_data=prior_dataset, device=device, device_indices=device_indices)

    def run_main_stage(
        self,
        task: LLMQuantTask,
        model_adapter: PipelineInterface,
        runner_type: RunnerType,
        save_path: Optional[Path] = None,
        device: DeviceType = DeviceType.NPU,
        device_indices: Optional[List[int]] = None,
        context=None,
    ) -> Tuple[BaseSummary, ...]:
        """主阶段：process + save，使用 ``spec.dataset``；返回本次组装的 summary 列表。"""
        quant_config = task.config
        dataset = self.load_dataset(quant_config.spec.dataset)
        get_logger().info("Create runner %s success", runner_type)
        runner = self.create_runner(runner_type, model_adapter)
        for process_cfg in quant_config.spec.process:
            runner.add_processor(processor_cfg=adapt_processor_for_runner(process_cfg, runner_type))
        if save_path is not None:
            for save_cfg in quant_config.spec.save:
                save_proc = self.build_save_processor_config(save_cfg, save_path)
                runner.add_processor(processor_cfg=adapt_processor_for_runner(save_proc, runner_type))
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
        """可选：将 context 调试信息持久化。"""
        if self.debug_info_persistence is None:
            return
        try:
            self.debug_info_persistence.save_from_context(ctx=ctx)
        except Exception as e:
            get_logger().warning("Failed to save debug info: %s", e)

    def create_model_adapter(
        self,
        model_type: Optional[str],
        model_path: Path,
        trust_remote_code: bool,
    ) -> IModel:
        """构造模型适配器。"""
        if self.model_factory is None:
            raise ToDoError(
                "model_factory is required",
                action="Please inject model_factory when constructing this Application.",
            )
        model_adapter = self.model_factory.create(model_type, model_path, trust_remote_code)
        get_logger().info("Using model adapter %s.", model_adapter.__class__.__name__)
        return model_adapter
