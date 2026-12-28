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

# pylint: disable=logging-fstring-interpolation

import functools
import os
from pathlib import Path
from typing import List, Optional

from msmodelslim.app.quant.common import (
    create_quant_task_from_path,
    log_entry_params,
    require_injected,
    run_quant_entry_precheck,
)
from msmodelslim.app.quant.sd_quant.dataset_loader_infra import DatasetLoaderInfra
from msmodelslim.app.quant.model_quant.key_info_persistence_infra import KeyInfoPersistenceInfra
from msmodelslim.app.quant.quant_config_export_infra import QuantConfigExportInfra
from msmodelslim.app.quant.quant_config_load_infra import QuantConfigLoadInfra
from msmodelslim.core.const import DeviceType
from msmodelslim.core.context import ContextManager, IContextFactory
from msmodelslim.app.quant.common.quant_summary import (
    FAQuantSummary,
    KVQuantSummary,
    LinearQuantSummary,
    QuantSummaryHook,
    summary_state,
)
from msmodelslim.core.devkit.summary import TimeSummary, finish_summaries
from msmodelslim.core.runner.layer_wise_runner import LayerWiseRunner
from msmodelslim.core.task.quant.interface import IQuantTaskFactory
from msmodelslim.core.task.quant.sd.config import (
    MultiExpertQuantConfig,
    MultimodalSDModelslimV1QuantConfig,
    MultimodalSDPipelineAdapter,
    validate_inference_config,
)
from msmodelslim.core.task.quant.sd.task import SdQuantTask
from msmodelslim.model import IModel, IModelFactory
from msmodelslim.utils.cache import load_cached_data_for_models, to_device
from msmodelslim.utils.exception import SchemaValidateError, ToDoError, UnsupportedError
from msmodelslim.utils.exception_decorator import exception_catcher
from msmodelslim.utils.logging import get_logger, logger_setter
from msmodelslim.utils.validation.conversion import convert_to_writable_dir
from .legacy_pipeline_interface import LegacyMultimodalPipelineInterface
from .pipeline_interface import MultimodalPipelineInterface


def _require_expert_calib_in_dict(expert_name: str, calib_data: dict, models: dict) -> None:
    if expert_name in calib_data:
        return
    expected = ", ".join(sorted(models.keys()))
    available = ", ".join(sorted(calib_data.keys())) if calib_data else "(empty)"
    raise SchemaValidateError(
        f"calib data missing for expert '{expert_name}'. "
        f"init_model experts: [{expected}]; calib_data keys: [{available}]. "
        f"Check multimodal_sd_config.dump_config (enable_dump, dump_data_dir), "
        f"calibration pth paths (calib_data_<task>_<expert>.pth), "
        f"and that prepare_calib_data or run_calib_inference completed for every expert.",
    )


@logger_setter("msmodelslim.app.quant.sd_quant")
class SdQuantApplication:
    """SD 量化独立入口。

    对外阶段::

        prepare_and_quantize / prepare_and_quantize_legacy → quantize_multi_expert_models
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
        if not isinstance(task, SdQuantTask):
            raise SchemaValidateError(
                f"{self.__class__.__name__} expects SdQuantTask, got {type(task).__name__}",
                action="Please use the matching config or entry.",
            )
        if self.quant_config_export_infra is not None:
            self.quant_config_export_infra.export_quant_config(task, model_type, save_path)

        self.check_model_type(model_type)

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

    @staticmethod
    def check_model_type(model_type: Optional[str]) -> None:
        """拒绝用通用 transformers 入口做 SD / DiT 量化。"""
        if model_type == "transformers":
            raise UnsupportedError(
                "DiT quantization is not supported for model_type transformers",
                action="Please use a dedicated model_type for multimodal models",
            )

    def create_model_adapter(self, model_type, model_path, trust_remote_code) -> IModel:
        if self.model_factory is None:
            raise ToDoError(
                "model_factory is required",
                action="Please inject model_factory when constructing this Application.",
            )
        model_adapter = self.model_factory.create(model_type, model_path, trust_remote_code)
        get_logger().info("Using model adapter %s.", model_adapter.__class__.__name__)
        return model_adapter

    def execute_task(
        self,
        task: SdQuantTask,
        model_adapter: MultimodalSDPipelineAdapter,
        save_path: Optional[Path],
        device: DeviceType = DeviceType.NPU,
        device_indices: Optional[List[int]] = None,
    ):
        if not isinstance(task, SdQuantTask):
            raise SchemaValidateError(
                "task must be a SdQuantTask",
                action="Please pass an SdQuantTask created by the quant task factory.",
            )
        if not isinstance(model_adapter, (LegacyMultimodalPipelineInterface, MultimodalPipelineInterface)):
            raise SchemaValidateError(
                "model must implement LegacyMultimodalPipelineInterface or MultimodalPipelineInterface",
            )
        if save_path is not None and not isinstance(save_path, Path):
            raise SchemaValidateError("save_path must be a Path or None")
        if not isinstance(device, DeviceType):
            raise SchemaValidateError("device must be a DeviceType")

        quant_config = task.config
        if device_indices is not None:
            get_logger().warning(
                "Specifying device indices is not supported in %s quant app. Device indices will be ignored.",
                "multimodal_sd_modelslim_v1",
            )
        if isinstance(model_adapter, LegacyMultimodalPipelineInterface):
            return self.prepare_and_quantize_legacy(quant_config, model_adapter, save_path, device)
        return self.prepare_and_quantize(quant_config, model_adapter, save_path, device)

    def quantize_multi_expert_models(self, config: MultiExpertQuantConfig):
        model_adapter = config.model_adapter
        if isinstance(model_adapter, LegacyMultimodalPipelineInterface):
            return self._quantize_multi_expert_models_legacy(config)
        return self._quantize_multi_expert_models(config)

    def _quantize_multi_expert_models_legacy(self, config: MultiExpertQuantConfig):
        """主仓兼容：通过 model_adapter.transformer 切换专家。"""
        model_adapter = config.model_adapter
        models = config.models
        calib_data = config.calib_data
        quant_config = config.quant_config
        save_path = config.save_path
        device = config.device

        original_transformer = model_adapter.transformer

        for expert_name, expert_model in models.items():
            get_logger().info(f"========== Quantizing {expert_name} ==========")

            _require_expert_calib_in_dict(expert_name, calib_data, models)

            model_adapter.transformer = expert_model

            if expert_name != '':
                expert_save_path = save_path.joinpath(f"{expert_name}")
                expert_save_path.mkdir(parents=True, exist_ok=True)
            else:
                expert_save_path = save_path

            if quant_config.spec.per_expert is not None and expert_name in quant_config.spec.per_expert:
                get_logger().info(f"========== Using per-expert process config for {expert_name} ==========")
            final_process_cfg = quant_config.spec.resolve_process_for_expert(expert_name)

            if expert_save_path is not None:
                get_logger().warning("========== QUANTIZATION: Prepare Save Path ==========")
                for save_cfg in quant_config.spec.save:
                    save_cfg.set_save_directory(expert_save_path)
                final_process_cfg += quant_config.spec.save
                get_logger().warning(f"prepare Persistence to {expert_save_path} success")

            if quant_config.spec.runner != "layer_wise":
                get_logger().warning("runner for multimodal_sd_v1 is not layer_wise, will be converted to layer_wise.")

            runner = LayerWiseRunner(adapter=model_adapter)
            ctx = self.context_factory.create()
            with ContextManager(ctx=ctx):
                for process_cfg in final_process_cfg:
                    runner.add_processor(processor_cfg=process_cfg)
                hook = QuantSummaryHook(
                    ctx,
                    model_path=model_adapter.model_path,
                    linear=LinearQuantSummary(),
                    fa=FAQuantSummary(),
                    kv=KVQuantSummary(),
                    time=TimeSummary(unit="layer", label="quant", unit_plural="layers"),
                )
                runner.add_hook(hook)

                try:
                    model_adapter.apply_quantization(
                        functools.partial(
                            runner.run,
                            calib_data=calib_data[expert_name],
                            device=device,
                            model=expert_model,
                        )
                    )
                    finish_summaries(hook.summaries, summary_state(ctx), title="QUANTIZATION SUMMARY")
                    get_logger().info(f"========== {expert_name} quantized, save to {expert_save_path} ==========")
                except Exception as e:
                    get_logger().error(f"========== {expert_name} quantization failed: {str(e)} ==========")
                    raise RuntimeError(f"========== {expert_name} quantization failed: {str(e)} ==========") from e

            if self.debug_info_persistence is not None:
                get_logger().info(f"==========SAVE DEBUG INFO for {expert_name}==========")
                try:
                    self.debug_info_persistence.save_from_context(ctx=ctx)
                except Exception as e:
                    get_logger().warning(f"Failed to save debug info: {e}")

        model_adapter.transformer = original_transformer

    def _quantize_multi_expert_models(self, config: MultiExpertQuantConfig):
        """按 expert 使用子适配器与 quantization_context。"""
        model_adapter = config.model_adapter
        models = config.models
        calib_data = config.calib_data
        quant_config = config.quant_config
        save_path = config.save_path
        device = config.device

        for expert_name, expert_model in models.items():
            get_logger().info(f"========== Quantizing {expert_name} ==========")

            _require_expert_calib_in_dict(expert_name, calib_data, models)

            expert_adapter = model_adapter.get_expert_adapter(expert_name)

            if expert_name != '':
                expert_save_path = save_path.joinpath(f"{expert_name}")
                expert_save_path.mkdir(parents=True, exist_ok=True)
            else:
                expert_save_path = save_path

            if quant_config.spec.per_expert is not None and expert_name in quant_config.spec.per_expert:
                get_logger().info(f"========== Using per-expert process config for {expert_name} ==========")
            final_process_cfg = quant_config.spec.resolve_process_for_expert(expert_name)

            if expert_save_path is not None:
                get_logger().warning("========== QUANTIZATION: Prepare Save Path ==========")
                for save_cfg in quant_config.spec.save:
                    save_cfg.set_save_directory(expert_save_path)
                final_process_cfg += quant_config.spec.save
                get_logger().warning(f"prepare Persistence to {expert_save_path} success")

            if quant_config.spec.runner != "layer_wise":
                get_logger().warning("runner for multimodal_sd_v1 is not layer_wise, will be converted to layer_wise.")

            runner = LayerWiseRunner(adapter=expert_adapter)
            ctx = self.context_factory.create()
            with ContextManager(ctx=ctx):
                for process_cfg in final_process_cfg:
                    runner.add_processor(processor_cfg=process_cfg)
                hook = QuantSummaryHook(
                    ctx,
                    model_path=expert_adapter.model_path,
                    linear=LinearQuantSummary(),
                    fa=FAQuantSummary(),
                    kv=KVQuantSummary(),
                    time=TimeSummary(unit="layer", label="quant", unit_plural="layers"),
                )
                runner.add_hook(hook)

                try:
                    with expert_adapter.quantization_context():
                        runner.run(
                            calib_data=calib_data[expert_name],
                            device=device,
                            model=expert_model,
                        )
                    finish_summaries(hook.summaries, summary_state(ctx), title="QUANTIZATION SUMMARY")
                    get_logger().info(f"========== {expert_name} quantized, save to {expert_save_path} ==========")
                except Exception as e:
                    get_logger().error(f"========== {expert_name} quantization failed: {str(e)} ==========")
                    raise RuntimeError(f"========== {expert_name} quantization failed: {str(e)} ==========") from e

            if self.debug_info_persistence is not None:
                get_logger().info(f"==========SAVE DEBUG INFO for {expert_name}==========")
                try:
                    self.debug_info_persistence.save_from_context(ctx=ctx)
                except Exception as e:
                    get_logger().warning(f"Failed to save debug info: {e}")

    def prepare_and_quantize_legacy(
        self,
        quant_config: MultimodalSDModelslimV1QuantConfig,
        model_adapter: LegacyMultimodalPipelineInterface,
        save_path: Optional[Path],
        device: DeviceType = DeviceType.NPU,
    ):
        """主仓兼容编排：set_model_args → load_pipeline → run_calib_inference。"""
        sd_config = quant_config.spec.multimodal_sd_config
        inference_raw = sd_config.resolve_inference_raw()
        if not inference_raw:
            raise SchemaValidateError(
                "Legacy pipeline requires inference_config or model_config in multimodal_sd_config.",
            )
        model_adapter.set_model_args(inference_raw)
        model_adapter.load_pipeline()

        get_logger().info("==========QUANTIZATION: Prepare Dataset==========")

        models = model_adapter.init_model(device)

        dump_config = quant_config.spec.multimodal_sd_config.dump_config
        if dump_config.enable_dump:
            config_dump_data_dir = dump_config.dump_data_dir
            if config_dump_data_dir:
                base_dir = config_dump_data_dir
            else:
                base_dir = save_path

            pth_file_path_list = {}
            for expert_name, _ in models.items():
                pth_file_path_list[expert_name] = os.path.join(
                    base_dir,
                    f"calib_data_{model_adapter.model_args.task_config}_{expert_name}.pth",
                )

            calib_data = load_cached_data_for_models(
                pth_file_path_list=pth_file_path_list,
                generate_func=model_adapter.run_calib_inference,
                models=models,
                dump_config=dump_config,
            )

            get_logger().info(f"prepare calib_data from {base_dir} success")
        else:
            get_logger().info(
                "enable_dump=False in config, skipping calibration data load/dump",
            )
            calib_data = {expert_name: None for expert_name in models}

        calib_data = to_device(calib_data, device.value)
        get_logger().info("==========QUANTIZATION: Run Quantization==========")

        config = MultiExpertQuantConfig(
            model_adapter=model_adapter,
            models=models,
            calib_data=calib_data,
            quant_config=quant_config,
            save_path=save_path,
            device=device,
        )

        self.quantize_multi_expert_models(config)

        get_logger().info("==========QUANTIZATION: END==========")

    def prepare_and_quantize(
        self,
        quant_config: MultimodalSDModelslimV1QuantConfig,
        model_adapter: MultimodalPipelineInterface,
        save_path: Optional[Path],
        device: DeviceType = DeviceType.NPU,
    ):
        """inference_config + dataset + inference_dump_calib_data。"""
        sd_config = quant_config.spec.multimodal_sd_config
        inference_config = validate_inference_config(model_adapter, sd_config)
        model_adapter.configure_runtime(inference_config)

        models = model_adapter.init_model(device)

        get_logger().info("==========QUANTIZATION: Prepare Dataset==========")
        dataset_name = quant_config.spec.dataset
        raw_dataset = self.dataset_loader.get_dataset_by_name(dataset_name)
        calib_dataset = model_adapter.handle_dataset(raw_dataset)
        dump_config = quant_config.spec.multimodal_sd_config.dump_config
        calib_data = model_adapter.prepare_calib_data(
            models=models,
            dump_config=dump_config,
            save_path=save_path,
            dataset=calib_dataset,
            inference_config=inference_config,
        )

        calib_data = to_device(calib_data, device.value)
        get_logger().info("==========QUANTIZATION: Run Quantization==========")

        config = MultiExpertQuantConfig(
            model_adapter=model_adapter,
            models=models,
            calib_data=calib_data,
            quant_config=quant_config,
            save_path=save_path,
            device=device,
        )

        self.quantize_multi_expert_models(config)

        get_logger().info("==========QUANTIZATION: END==========")
