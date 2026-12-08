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

from contextlib import nullcontext
from typing import Any, List, Optional

import torch

from msmodelslim.core.const import DeviceType
from msmodelslim.core.runner.layer_wise_runner import LayerWiseRunner
from msmodelslim.core.runner.pipeline_interface import PipelineInterface
from msmodelslim.core.quant_service.dataset_loader_infra import DatasetLoaderInfra
from msmodelslim.core.context import ContextManager
from msmodelslim.core.context.interface import IContextFactory
from msmodelslim.core.quantization_algorithm.analysis.distributed_utils import (
    merge_rank_payloads,
    read_layer_analysis_result,
)
from msmodelslim.core.quantization_algorithm.analysis.unary_operator.metrics.ra_compress import (
    build_random_token_calib,
    is_random_token_metric,
)
from msmodelslim.utils.exception import InvalidDatasetError, MisbehaviorError
from msmodelslim.utils.logging import logger_setter, get_logger
from msmodelslim.utils.seed import seed_all

from .pipeline_loader_infra import AnalysisPipelineLoaderInfra
from ..interface import (
    AnalysisConfig,
    AnalysisResult,
    AnalysisScope,
    IAnalysisService,
)


@logger_setter()
class PipelineAnalysisService(IAnalysisService):
    """Analysis service for layer sensitivity evaluation using various methods"""

    def __init__(
        self,
        dataset_loader: DatasetLoaderInfra,
        context_factory: IContextFactory,
        pipeline_loader: AnalysisPipelineLoaderInfra,
        vlm_dataset_loader: Optional[DatasetLoaderInfra] = None,
    ):
        self.dataset_loader = dataset_loader
        self.vlm_dataset_loader = vlm_dataset_loader
        self.context_factory = context_factory
        self.pipeline_loader = pipeline_loader

    def _iter_dataset_loaders(self) -> List[DatasetLoaderInfra]:
        """Candidate loaders in try order; not bound to a specific model adapter."""
        loaders: List[DatasetLoaderInfra] = []
        if self.dataset_loader is not None:
            loaders.append(self.dataset_loader)
        if self.vlm_dataset_loader is not None:
            loaders.append(self.vlm_dataset_loader)
        return loaders

    def _load_calib_dataset(self, calib_dataset: str) -> Any:
        """
        Try each registered dataset loader until one loads successfully.

        Loaders are format routers (text jsonl / multimodal dir / ...), not tied to
        model adapter type. First non-None result wins.

        Only expected load failures (MisbehaviorError: InvalidDataset /
        SchemaValidate / SecurityError from path checks, etc.) fall through to
        the next loader; programming errors propagate. If every loader fails,
        raise InvalidDatasetError so the CLI exits non-zero.
        """
        errors: List[str] = []
        for loader in self._iter_dataset_loaders():
            loader_name = loader.__class__.__name__
            try:
                calib_data = loader.get_dataset_by_name(calib_dataset)
            except MisbehaviorError as exc:
                get_logger().info(
                    "Dataset loader %s could not load %s: %s",
                    loader_name,
                    calib_dataset,
                    exc,
                )
                errors.append(f"{loader_name}: {exc}")
                continue
            if calib_data is None:
                get_logger().info(
                    "Dataset loader %s returned None for %s, trying next loader",
                    loader_name,
                    calib_dataset,
                )
                errors.append(f"{loader_name}: returned None")
                continue
            get_logger().info(
                "Loaded calibration dataset %s with %s (%d samples)",
                calib_dataset,
                loader_name,
                len(calib_data) if hasattr(calib_data, "__len__") else -1,
            )
            return calib_data

        detail = "; ".join(errors) if errors else "no dataset loaders registered"
        raise InvalidDatasetError(
            f"Failed to load calibration dataset {calib_dataset}: {detail}",
            action="Please check --calib_dataset path/format, or register a compatible loader.",
        )

    def analyze(
        self,
        model_adapter: PipelineInterface,
        analysis_config: AnalysisConfig,
        device: DeviceType = DeviceType.NPU,
        device_indices: Optional[List[int]] = None,
    ):
        """
        Analyze layer sensitivity based on configuration.
        """
        get_logger().info("==========ANALYSIS: Starting Layer Analysis==========")
        get_logger().info("Analysis scope: %s", analysis_config.scope.value)
        get_logger().info("Analysis metrics: %s", analysis_config.metrics)
        if analysis_config.scope == AnalysisScope.LINEAR:
            get_logger().info("linear_pattern: %s", analysis_config.linear_pattern)
        elif analysis_config.scope == AnalysisScope.LAYER:
            get_logger().info("quant_modules: %s", analysis_config.quant_modules)
        elif analysis_config.scope == AnalysisScope.ATTN_HEAD:
            get_logger().info("attn_head: attention head analysis (ra_compress)")
        else:
            get_logger().info("attn: all attention modules")

        if device is DeviceType.NPU:
            torch.npu.set_compile_mode(jit_compile=False)

        # 固定随机种子并启用确定性算法，保证敏感层分数跨运行严格可复现。
        # 注意: seed_all 内部会调用 torch.use_deterministic_algorithms(False)，
        # 因此需要在它之后再显式开启确定性模式（NPU MatMul 默认在部分
        # M 维度下存在非确定累加，见 attention_mse 分数波动的根因分析）。
        if device is DeviceType.NPU and device_indices and len(device_indices) == 1:
            torch.npu.set_device(f"npu:{device_indices[0]}")
        common_seed = 42
        seed_all(seed=common_seed, mode=True)
        torch.use_deterministic_algorithms(True)

        if is_random_token_metric(analysis_config.metrics):
            # ra_compress 自带随机重复段校准输入：token id 由 ra_compress 组件直接构造，并在运行期
            # 于模型前向口顶替（见 ra_compress.calib_input）；此处只取占位样本驱动
            # 「数据集 → 模型输入」流程，不读 --calib_dataset
            calib_data, forward_override = build_random_token_calib(model_adapter)
        else:
            calib_data = self._load_calib_dataset(analysis_config.calib_dataset)
            forward_override = nullcontext()

        use_dp = device_indices is not None and len(device_indices) > 1
        if use_dp:
            from msmodelslim.core.runner.dp_layer_wise_runner import DPLayerWiseRunner

            get_logger().info(
                "Using DPLayerWiseRunner for multi-device analysis on devices %s",
                device_indices,
            )
            runner = DPLayerWiseRunner(adapter=model_adapter)
        else:
            runner = LayerWiseRunner(adapter=model_adapter)

        ctx = self.context_factory.create(is_distributed=use_dp)

        with ContextManager(ctx=ctx), forward_override:
            builder = self.pipeline_loader.get_pipeline_builder(analysis_config.metrics)
            processor_configs = builder.template_modules(analysis_config.template_substitute_list()).create()
            for cfg in processor_configs:
                runner.add_processor(cfg)

            returned_payload = runner.run(calib_data=calib_data, device=device, device_indices=device_indices)

        # adaptive 数据面为进程内：DP 路径结果经 context 结果区回传（#62，runner 返回
        # {rank: 原样载荷}，完整性校验在 ResultZone 内）；多 rank 业务合并在此消费方完成。
        # 无结果区载荷时回退共享通道：default 上下文的 state 位于 manager
        # 共享字典（跨进程可见），单进程场景结果本就在本进程 ctx 内。
        merged = merge_rank_payloads(list(returned_payload.values())) if returned_payload else None
        if merged is not None:
            published = merged
        else:
            # Prefer shared state (DP parent ↔ child); debug is process-local only.
            published = read_layer_analysis_result(ctx)
        layer_scores = published["layer_scores"]
        method = published["method"]
        if published.get("quant_modules") is not None:
            result_patterns = list(published["quant_modules"])
        elif published.get("patterns") is not None:
            result_patterns = list(published["patterns"])
        else:
            result_patterns = analysis_config.template_substitute_list()

        result = AnalysisResult(
            layer_scores=layer_scores,
            method=method,
            patterns=result_patterns,
        )

        return result
