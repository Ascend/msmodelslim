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

from typing import Callable, List, Optional, Literal, Annotated

from pydantic import Field, model_validator, AfterValidator
import torch
from torch import distributed as dist
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.quantizer.linear import LinearQuantizer, LinearQConfig
from msmodelslim.core.quantization_schema.qal.qregistry import QABCRegistry
from msmodelslim.core.quantization_algorithm.base import AutoSessionProcessor, AutoProcessorConfig
from msmodelslim.utils.config_map import ConfigSet
from msmodelslim.utils.distributed import DistHelper, DistributedTaskScheduler
from msmodelslim.utils.logging import get_logger, logger_setter
from msmodelslim.utils.validation.pydantic import validate_str_length


class LinearProcessorConfig(AutoProcessorConfig):
    """线性层（Linear）量化处理器配置。

    位于 `spec.process[]`，由 `type: linear_quant` 分派；对匹配的线性层应用 `qconfig`
    中的激活/权重量化方式（w8a8、w4a16 等由 `qconfig` 决定）。
    """

    type: Literal["linear_quant"] = Field(default="linear_quant", description="处理器类型，固定为 `linear_quant`。")
    qconfig: LinearQConfig = Field(description="激活与权重的量化配置，见《LinearQConfig 配置说明》。")
    include: List[Annotated[str, AfterValidator(validate_str_length())]] = Field(
        default_factory=lambda: ["*"], description="包含的模块名称模式，默认 `*` 匹配全部模块"
    )
    exclude: List[Annotated[str, AfterValidator(validate_str_length())]] = Field(
        default_factory=lambda: [], description="排除的模块名称模式，优先级高于 `include`"
    )

    @model_validator(mode='after')
    def validate_qconfig(self) -> 'LinearProcessorConfig':
        """校验 qconfig：act/weight 的 (dtype, scope, symmetric, method) 组合必须有已注册量化器实现（如 int8_per_channel+minmax），否则报错；再调用所选量化器的 validate_ext_config，当前 GPTQ 要求 ext 中的 percdamp/block_size/group_size 均为正数。"""
        LinearQuantizer(self.qconfig).validate_config()
        return self


def _warning_unmatched_pattern(name: str, config_set: ConfigSet) -> None:
    unmatched_keys = config_set.unmatched_keys()
    unmatched_keys = list(filter(lambda x: x != "*", unmatched_keys))
    if unmatched_keys:
        get_logger().warning(
            "These %s patterns are not matched any module, please ensure this is as expected: %s", name, unmatched_keys
        )


@QABCRegistry.register(dispatch_key=LinearProcessorConfig, abc_class=AutoSessionProcessor)
@logger_setter(prefix="msmodelslim.core.quantization_algorithm.linear_quant")
class LinearQuantProcessor(AutoSessionProcessor):
    def __init__(
        self,
        model: nn.Module,
        config: LinearProcessorConfig,
        adapter: Optional[object] = None,
    ):
        super().__init__(model)
        self.config = config
        self.include = ConfigSet(config.include)
        self.exclude = ConfigSet(config.exclude)

        self.dist_helper = None

    def is_data_free(self) -> bool:
        """
        判断是否是data free场景
        通过检查 LinearQuantizer 是否data free场景

        Returns:
            bool: 是否data free场景
        """
        return LinearQuantizer(self.config.qconfig).is_data_free()

    def support_distributed(self) -> bool:
        """
        判断是否支持分布式
        通过检查 LinearQuantizer 是否支持分布式来判断

        Returns:
            bool: 是否支持分布式
        """
        # 创建一个临时的 LinearQuantizer 实例来检查是否支持分布式
        temp_quantizer = LinearQuantizer(self.config.qconfig)
        return temp_quantizer.support_distributed()

    def post_run(self) -> None:
        _warning_unmatched_pattern("include", self.include)
        _warning_unmatched_pattern("exclude", self.exclude)

    def preprocess(self, request: BatchProcessRequest) -> None:
        # 在preprocess时创建DistHelper，传入prefix信息
        if dist.is_initialized():
            self.dist_helper = DistHelper(request.module, prefix=request.name)
        self._install_quantizer(request.name, request.module)
        # data-free 权重量化器无需激活，按 shared 模块分摊到各 rank 做校准计算
        if dist.is_initialized() and self.dist_helper is not None:
            self._calibrate_weights(request.name, request.module)

    def postprocess(self, request: BatchProcessRequest) -> None:
        # 各 rank 的 forward 耗时可能不对称（MoE 路由/分片样本差异），先对齐再进入
        # 逐模块的统计量合并 / 量化收尾，避免快 rank 提前进入 collective 后等待
        # 慢 rank 触发 HCCL 超时。
        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.barrier()
        # 校准结束后统一收尾：权重侧校准收尾 + 激活侧跨 rank 统计量合并
        self._finalize_calibration(request.name, request.module)
        if dist.is_initialized() and self.dist_helper is not None:
            self._quantize_weights(request.name, request.module)
        self._deploy(request.name, request.module)
        # 清理分布式辅助类
        self.dist_helper = None

    def _finalize_calibration(self, prefix: str, module: nn.Module) -> None:
        """校准 forward 结束后统一收尾（单卡与多卡均走此路径）。

        对每个目标模块调用 LinearQuantizer.finalize_calibration()（权重侧校准收尾 +
        激活侧跨 rank 统计量合并，契约见量化器协议），返回 False 表示未收集到激活、
        应跳过量化。

        forward 阶段各 rank 本地累积统计量（不做通信）；此处统一 finalize，避免 MoE
        稀疏激活下部分 rank 的专家未被路由（forward 未调用）导致 collective
        参与不一致而死锁。shared 模块所有 rank 参与，local_only 模块仅持有该
        模块的 rank 参与（此时 sync=False，收尾不会发起集合通信）。
        """
        for name, submodule in self._iter_target_modules(prefix, module, LinearQuantizer):
            if not submodule.finalize_calibration():
                get_logger().warning(
                    "Skipping quantization for %s: no calibration activations on any rank "
                    "(Linear may be an unused MoE expert).",
                    name,
                )

    def _install_quantizer(self, prefix: str, module: nn.Module) -> None:
        for name, submodule in self._iter_target_modules(prefix, module, nn.Linear):
            self._process_linear(name, submodule)

    def _deploy(self, prefix: str, module: nn.Module) -> None:
        for name, submodule in module.named_modules(prefix=prefix):
            if hasattr(submodule, "deploy"):
                self.model.set_submodule(name, submodule.deploy())

    def _process_linear(self, full_name: str, module: nn.Linear) -> None:
        """
        处理线性层，判断是否需要启用同步操作

        同步操作的启用条件：
        1. 分布式已启动 (dist.is_initialized())
        2. 该模块是共享的 (is_shared)

        Args:
            full_name: 模块全名
            module: 线性层模块
        """
        quantizer = LinearQuantizer(self.config.qconfig)

        # 判断是否需要启用同步操作
        if self.dist_helper is not None and self.dist_helper.is_shared(full_name):
            quantizer.enable_sync()

        quantizer.setup(module)
        self.model.set_submodule(full_name, quantizer)

    def _calibrate_weights(self, prefix: str, module: nn.Module) -> None:
        """对 data-free 权重量化器做校准计算。

        这类量化器不需要激活输入，校准只依赖权重本身；各 rank 都持有的模块（shared）
        通过任务调度分摊到不同 rank 上计算，避免重复计算。
        """
        candidates = sorted(
            name
            for name, sub in self._iter_target_modules(prefix, module, LinearQuantizer)
            if sub.weight_quantizer.is_data_free() and self.dist_helper.is_shared(name)
        )
        self._schedule_tasks(self._calibrate_weight_quantizer, "data-free", candidates)

    def _quantize_weights(self, prefix: str, module: nn.Module) -> None:
        """对有校准依赖的权重量化器完成量化（此时校准状态已确定）。

        各 rank 都持有的模块（shared）由调度器分派给单个 rank 计算、再把结果同步给
        其余 rank，避免重复做同一份昂贵计算；只在部分 rank 上存在的模块（如模型分片）
        既没有重复计算、也没有结果需要分发，直接本地计算。

        注意：前者要求各 rank 提交的任务集逐项一致，因此不能把「只在部分 rank 上
        存在」的模块混进来。
        """
        shared: List[str] = []
        for name, sub in self._iter_target_modules(prefix, module, LinearQuantizer):
            weight_quantizer = sub.weight_quantizer
            if weight_quantizer.is_data_free() or not weight_quantizer.is_calibration_ready():
                continue
            if self.dist_helper is not None and self.dist_helper.is_shared(name):
                shared.append(name)
                continue
            self._quantize_weight_quantizer(name)
        self._schedule_tasks(self._quantize_weight_quantizer, "calibrated", sorted(shared))

    def _iter_target_modules(self, prefix: str, module: nn.Module, cls: type):
        """按类型 + include/exclude 过滤目标模块，产出 (name, submodule)。"""
        for name, submodule in module.named_modules(prefix=prefix):
            if not isinstance(submodule, cls):
                continue
            if name not in self.include or name in self.exclude:
                continue
            yield name, submodule

    def _schedule_tasks(self, fn: Callable[[str], None], tag: str, modules: List[str]) -> None:
        """把若干模块的计算任务提交给任务调度器，由各 rank 分工执行后同步结果。

        ``fn`` 接收模块名；任务依赖该模块的 ``weight_quantizer``，调度器据此按模块
        粒度建立依赖并同步计算结果。
        """
        if not modules:
            return

        rank = dist.get_rank()
        world_size = dist.get_world_size()
        get_logger().debug(
            "LinearQuantProcessor: submitting %s %s tasks, rank=%s/%s",
            len(modules),
            tag,
            rank,
            world_size,
        )

        with DistributedTaskScheduler(self.model) as dts:
            for name in modules:
                dts.submit(
                    fn=fn,
                    args=(name,),
                    dependencies=[name + ".weight_quantizer"],
                    parallel=True,
                )
            dts.run()

    def _calibrate_weight_quantizer(self, module_name: str) -> None:
        """data-free 权重量化器的校准计算（无需激活输入）。"""
        weight_quantizer = self.model.get_submodule(module_name).weight_quantizer
        with torch.no_grad():
            _ = weight_quantizer.forward(None)

    def _quantize_weight_quantizer(self, module_name: str) -> None:
        """完成单个模块的权重量化。"""
        weight_quantizer = self.model.get_submodule(module_name).weight_quantizer
        with torch.no_grad():
            _ = weight_quantizer.get_q_storage()
