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

from typing import List, Optional, Any
import os

from torch import nn
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.multiprocessing.spawn import ProcessRaisedException

from msmodelslim.core.const import DeviceType
from msmodelslim.core.context.adaptive_context.result_zone import try_publish_error
from msmodelslim.core.runner.layer_wise_runner import LayerWiseRunner
from msmodelslim.core.runner.pipeline_interface import PipelineInterface
from msmodelslim.core.quantization_algorithm.base import AutoProcessorConfig
from msmodelslim.core.quantization_algorithm.base import AutoSessionProcessor
from msmodelslim.utils.config import msmodelslim_config
from msmodelslim.utils.device import bind_npu_cpus
from msmodelslim.utils.distributed import find_free_port, setup_distributed
from msmodelslim.utils.logging import logger_setter, get_logger, set_logger_level
from msmodelslim.utils.seed import seed_all
from msmodelslim.core.runner.generated_runner import get_input_datas
from msmodelslim.utils.exception import UnsupportedError
from msmodelslim.core.context import ContextManager, IContext, get_current_context
from msmodelslim.core.context.summary import SummaryContext
from msmodelslim.core.quantization_algorithm.analysis.distributed_utils import (
    try_read_layer_analysis_result,
)
from msmodelslim.utils.distributed import (
    clear_distributed_task_work_queue,
    set_distributed_task_work_queue,
)


@logger_setter()
class DPLayerWiseRunner(LayerWiseRunner):
    """
    Distributed Data Parallel Layer-Wise Runner for multi-device quantization.
    This runner inherits from LayerWiseRunner and adds distributed execution support.

    It handles:
    1. Setting up distributed environment
    2. Launching multiple processes
    3. Running quantization on each device
    """

    def __init__(
        self,
        adapter: PipelineInterface,
        offload_device: str = "meta",
        backend: str = "hccl",
    ):
        """
        Initialize DPLayerWiseRunner.

        Args:
            adapter: PipelineInterface instance
            offload_device: Device to offload model layers to (default: 'meta')
            backend: Distributed backend ('hccl' for NPU, 'nccl' for CUDA)
        """
        super().__init__(adapter, offload_device=offload_device)
        self.backend = backend

    @staticmethod
    def convert_to_distributed_config_if_needed(processor_cfg: AutoProcessorConfig) -> AutoProcessorConfig:
        """
        Convert AscendV1Config to DistributedAscendV1Config if needed for distributed saving.

        Args:
            processor_cfg: Processor configuration to check and convert

        Returns:
            Converted processor configuration (or original if no conversion needed)
        """
        from msmodelslim.core.quant_service.modelslim_v1.save.ascendv1 import AscendV1Config
        from msmodelslim.core.quant_service.modelslim_v1.save.ascendv1_distributed import DistributedAscendV1Config

        if isinstance(processor_cfg, AscendV1Config) and not isinstance(processor_cfg, DistributedAscendV1Config):
            # Convert to DistributedAscendV1Config
            distributed_cfg = DistributedAscendV1Config(
                type="ascendv1_saver_distributed",
                save_directory=processor_cfg.save_directory,
                part_file_size=processor_cfg.part_file_size,
                ext=processor_cfg.ext,
            )
            get_logger().info("Converted AscendV1Config to DistributedAscendV1Config for distributed saving")
            return distributed_cfg

        return processor_cfg

    def distributed_worker(
        self,
        rank: int,
        world_size: int,
        device_indices: List[int],
        model: Optional[nn.Module],
        calib_data: Optional[List[Any]],
        device: DeviceType,
        master_port: int = 29500,
        shared_ctx=None,
        work_queue=None,
        summary_enabled: bool = False,
    ):
        """
        Worker function for distributed execution.

        Args:
            rank: Process rank (0-based index in the process group)
            world_size: Total number of processes
            device_indices: List of device indices to use (e.g., [0, 1, 2, 3])
            model: Model to quantize (optional)
            calib_data: Calibration data (optional)
            device: Target device type
            master_port: Master port for distributed communication
            shared_ctx: Shared context instance
            work_queue: ``multiprocessing.Queue`` created in parent before ``spawn``，用于任务并行调度器在各 rank 抢任务。
            summary_enabled: Record summary only when the parent received an explicit context.
        """
        try:
            with ContextManager(ctx=shared_ctx):
                set_logger_level(msmodelslim_config.env_vars.log_level)

                # Get the actual device index for this rank
                actual_device_idx = device_indices[rank]

                # Setup distributed environment
                # rank is used for process group communication, actual_device_idx is used for device selection
                setup_distributed(
                    rank, world_size, self.backend, device_index=actual_device_idx, master_port=master_port
                )
                # Bind this worker to its own NPU's CPU slice (keyed on the current
                # device, independent of the process group) before anything heavy runs.
                bind_npu_cpus()

                if work_queue is not None:
                    set_distributed_task_work_queue(work_queue)
                    get_logger().debug(
                        "Rank %s injected distributed task queue: type=%s",
                        rank,
                        type(work_queue).__name__,
                    )

                get_logger().info(
                    "Rank %s/%s initialized on device %s (device index %s) with backend %s",
                    rank,
                    world_size,
                    actual_device_idx,
                    actual_device_idx,
                    self.backend,
                )

                # 与父进程保持一致：固定随机种子并启用确定性算法。
                # spawn 子进程不继承父进程的 torch 全局状态，必须在此重新初始化，
                # 否则 DP 分析下各 rank 的 NPU MatMul 仍会走非确定累加路径。
                common_seed = 42
                seed_all(seed=common_seed, mode=True)
                torch.use_deterministic_algorithms(True)

                # Initialize model in distributed environment
                _ = get_input_datas(self.adapter, calib_data, DeviceType.CPU)

                if model is None:
                    get_logger().info('Start to init model in distributed environment')
                    model = self.adapter.init_model(device=DeviceType.CPU)
                    get_logger().info('Init model success in distributed environment')

                # Check if all processors support distributed execution (only rank 0 performs check)
                unsupported_processors = self._check_distributed_support(self.process_config_list, model)

                if unsupported_processors:
                    # Found unsupported processors, raise error
                    unsupported_names = [str(p) for p in unsupported_processors]
                    error_msg = (
                        f"The following processors do not support distributed quantization: {unsupported_names}. "
                        f"Please check the processor configuration."
                    )
                    get_logger().error(error_msg)
                    raise UnsupportedError(error_msg)

                # Execute quantization (based on layer_wise_runner.run)
                processor_list = self.process_config_list.copy()
                self.preprocess_processor(processor_list, model, device=device)

                from msmodelslim.core.base.protocol import DataUnit

                data_recorder = DataUnit(None, None)
                process_units = self.build_process_unit(
                    processor_list,
                    model=model,
                    adapter=self.adapter,
                    calib_data=calib_data,
                    data_recorder=data_recorder,
                )

                summary_context = SummaryContext.from_context(shared_ctx if summary_enabled else None)
                self.generated_schedule(process_units, model, calib_data, summary_context=summary_context)

                # adaptive 数据面为进程内，父进程无法经 ctx 回读本进程写入的结果；
                # 已发布的分析结果经 context 原生结果区回传（#62，blake2b 完整性校验）。
                # default（SharedDictContext）state 跨进程可见，无结果区，跳过发布；
                # 量化等未发布场景不发布，不影响原语义。
                payload = try_read_layer_analysis_result(shared_ctx)
                if payload is not None:
                    zone = getattr(shared_ctx, "result_zone", None)
                    if zone is not None and zone.available:
                        zone.publish(dist.get_rank(), payload)
                return None

        except Exception as e:
            get_logger().error("Error in rank %s: %s", rank, e)
            # #62 拍板：worker 异常经结果区错误槽回传原始异常对象（类型保真）——
            # torch mp.spawn 的跨进程异常只带 traceback 字符串，原异常类型丢失，
            # 父进程侧工程异常（如 Code 205）会被顶层兜底装饰器误包为 500。
            # 尽力而为：发布失败（异常不可 pickle/通道断开）仅告警，父进程
            # 拿不到错误槽则维持现状（ProcessRaisedException → 500）。
            try_publish_error(shared_ctx, rank, e)
            raise
        finally:
            clear_distributed_task_work_queue()
            if dist.is_initialized():
                dist.destroy_process_group()

    def run(
        self,
        model: nn.Module = None,
        calib_data: Optional[List[Any]] = None,
        device: DeviceType = DeviceType.NPU,
        device_indices: Optional[List[int]] = None,
        context: Optional[IContext] = None,
    ):
        """
        Run distributed quantization.

        This method sets up the distributed environment and launches multiple processes
        for parallel quantization across multiple devices.

        Args:
            model: Model to quantize (optional)
            calib_data: Calibration data (optional)
            device: Target device type
            device_indices: List of device indices to use (e.g., [0, 1, 2, 3])
            context: Summary carrier; None disables summary, processors still get ``get_current_context()``.
        """
        if device_indices is None or len(device_indices) <= 1:
            get_logger().warning("Number of devices <= 1, falling back to single-device execution")
            return super().run(model, calib_data, device, device_indices, context=context)

        world_size = len(device_indices)

        get_logger().info(
            "Starting distributed execution with %s devices: %s. ",
            world_size,
            device_indices,
        )

        try:
            # Set multiprocessing start method
            mp.set_start_method('spawn', force=True)

            # Ownership principle: if we set MASTER_PORT ourselves, clean it after spawn
            # to avoid contaminating subsequent mp.spawn calls in multi-stage quantization.
            # If MASTER_PORT was preset externally (e.g. via env), leave it intact.
            _port_set_by_us = False
            if 'MASTER_PORT' not in os.environ:
                master_port = find_free_port()
                os.environ['MASTER_PORT'] = str(master_port)
                _port_set_by_us = True
                get_logger().info("Main process: Using port %s for distributed quantization", master_port)
            else:
                master_port = int(os.environ['MASTER_PORT'])
                get_logger().info(
                    "Main process: Using existing MASTER_PORT %s for distributed quantization", master_port
                )

            # Ambient context goes to processors only; summary needs an explicit context (namespace pre-created here).
            shared_ctx = context if context is not None else get_current_context()
            summary_enabled = SummaryContext.from_context(context).enabled

            # Cross-process shared task queue: created by parent process before spawn,
            # injected globally for access by all ranks.
            ctx = mp.get_context("spawn")
            work_queue = ctx.Queue()
            get_logger().info("Distributed task shared queue enabled (spawn ctx.Queue()).")
            get_logger().debug("Parent created distributed task queue: type=%s", type(work_queue).__name__)

            try:
                # Start distributed execution; analysis results are published
                # to the context result zone by each child process (#62).
                mp.spawn(
                    self.distributed_worker,
                    args=(
                        world_size,
                        device_indices,
                        model,
                        calib_data,
                        device,
                        master_port,
                        shared_ctx,
                        work_queue,
                        summary_enabled,
                    ),
                    nprocs=world_size,
                    join=True,
                )
            except ProcessRaisedException as spawn_exc:
                # #62 拍板：torch spawn 跨进程异常只带 traceback 字符串（原异常
                # 对象类型丢失）——先查结果区错误槽解包原始异常：工程异常
                # （ModelslimError，如 Code 205）原样直达顶层，不被兜底装饰器
                # 误包为 500；无错误槽（发布失败/非 adaptive/不可 pickle）则
                # 维持现状（re-raise ProcessRaisedException → 500）。
                zone = getattr(shared_ctx, "result_zone", None)
                original = None
                if zone is not None and zone.available:
                    original = zone.fetch_errors(ranks=list(range(world_size)))
                if original is not None:
                    get_logger().error(
                        "Rank failure propagated via result zone (original exception restored): %r",
                        original,
                    )
                    raise original from spawn_exc
                raise
            finally:
                if _port_set_by_us:
                    os.environ.pop('MASTER_PORT', None)
            # join=True：所有 rank 已结束（发布已完成或 worker 已失败）。
            # 拉取各 rank 原样载荷（验签/隔离在 ResultZone 内），业务合并由消费方处理。
            zone = getattr(shared_ctx, "result_zone", None)
            if zone is None or not zone.available:
                return {}
            return zone.fetch_all(ranks=list(range(world_size)))
        except Exception as e:
            get_logger().error("Failed to start distributed execution: %s", e)
            raise

    def add_processor(self, processor_cfg: AutoProcessorConfig, append: bool = True):
        """
        Add a processor configuration to the runner.

        For DPLayerWiseRunner, this method automatically converts AscendV1Config
        to DistributedAscendV1Config for distributed saving support.

        Args:
            processor_cfg: Processor configuration to add
            append: If True, append to the end; if False, insert at the beginning
        """
        # Convert AscendV1Config to DistributedAscendV1Config if needed
        converted_cfg = self.convert_to_distributed_config_if_needed(processor_cfg)

        if append:
            self.process_config_list.append(converted_cfg)
        else:
            self.process_config_list.insert(0, converted_cfg)

    def _check_distributed_support(
        self, processor_list: List[AutoProcessorConfig], model: nn.Module
    ) -> List[AutoSessionProcessor]:
        """
        Check which processors support distributed execution.

        Args:
            processor_list: List of processor configurations to check
            model: Model instance (needed to create processor instances)

        Returns:
            List of processors that do NOT support distributed execution
        """
        # Create processor instances to check distributed support
        processors: List[AutoSessionProcessor] = []
        for processor_config in processor_list:
            processor = AutoSessionProcessor.from_config(model, processor_config, self.adapter)
            processors.append(processor)

        # Find processors that do not support distributed execution
        unsupported_processors = [processor for processor in processors if not processor.support_distributed()]

        return unsupported_processors
