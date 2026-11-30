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

激活值采集 Processor（**验收工具**，非生产交付件——issue #216 评审拍板 D3）。

定位：用于验证"上下文容量自适应拓展"特性的测试工具——往当前上下文写入
大激活以触发三级下放/容量耗尽路径。原位于生产目录
``msmodelslim/core/quantization_algorithm/analysis/activation_collector``，
结果区（#62）上线后已不再被 runner 依赖，按评审意见移出生产注册面。

使用方式（CLI 端到端验收，须与 CLI 同进程注册）::

    PYTHONPATH=<本文件所在目录> python -c \\
        "import activation_collector_tool; from msmodelslim.cli.__main__ import main; main()" \\
        quant --debug --config_path <yaml> ...

import 本模块即完成 ``QABCRegistry`` 注册，随后 ``spec.process: [{type:
"activation_collector"}]`` 可正常解析。将每个目标层（默认 ``nn.Linear``）
的前向输出激活写入 ``ctx[layer_name].state[state_key]``：写入触发多级缓存
按容量水位自动下放（device -> memory -> disk）与读时提升，容量耗尽时抛出
``ContextCapacityError``（验收 s4/s8 的预期异常路径）。
"""

import functools
from typing import Annotated, Any, Dict, List, Literal, Optional

from pydantic import AfterValidator, Field
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.context import get_current_context
from msmodelslim.core.quantization_schema.qal.qregistry import QABCRegistry
from msmodelslim.core.quantization_algorithm.analysis.methods_base import AnalysisTargetMatcher
from msmodelslim.core.quantization_algorithm.base import AutoProcessorConfig, AutoSessionProcessor
from msmodelslim.utils.exception import UnexpectedError
from msmodelslim.utils.logging import get_logger
from msmodelslim.utils.validation.pydantic import validate_str_length

try:  # torch 为可选依赖（与项目其它 processor 一致）
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore


class ActivationCollectorProcessorConfig(AutoProcessorConfig):
    """激活值采集 Processor 配置。"""

    type: Literal["activation_collector"] = "activation_collector"
    patterns: List[Annotated[str, AfterValidator(validate_str_length())]] = Field(
        default_factory=lambda: ["*"],
        description="目标层名匹配模式（fnmatch），默认匹配所有层",
    )
    state_key: str = Field(
        default="act",
        description="激活值写入 ctx[layer_name].state 时的键名",
    )
    detach: bool = Field(
        default=True,
        description="是否将捕获的激活从计算图中 detach",
    )


class _LinearMatcher(AnalysisTargetMatcher):
    """匹配 nn.Linear 叶子层。"""

    def _matches(self, module: nn.Module) -> bool:
        return isinstance(module, nn.Linear)


@QABCRegistry.register(dispatch_key=ActivationCollectorProcessorConfig, abc_class=AutoSessionProcessor)
class ActivationCollectorProcessor(AutoSessionProcessor):
    """采集各目标层前向激活并写入当前上下文。

    生命周期：
      - ``pre_run``：校验上下文存在。
      - ``preprocess``：在目标 ``nn.Linear`` 上注册前向 hook。
      - ``process``（基类）：执行前向，hook 触发时**即时写入**
        ``ctx[layer_name].state[state_key]``（存入即托管），逐层触发
        多级缓存的选层/下放/记账；容量耗尽抛 ``ContextCapacityError``
        并经 torch hook 机制传播中断 forward。
      - ``postprocess``：移除 hook 句柄。
      - ``post_run``：输出采集层计数。

    即时写入的内存依据（issue #216 需求"每层激活值存入上下文"的流式语义）：
    forward 期间 HBM 峰值 = 权重 + 单层激活 + device tier 上限，与序列长度/
    层数解耦；批量的"先攒后写"会让 64 层激活以 Python 引用钉死在 HBM，
    在 32GB 卡（910B4）上大序列场景必然物理 OOM（910B3 64GB 掩盖）。
    """

    def __init__(
        self,
        model: nn.Module,
        config: ActivationCollectorProcessorConfig,
        adapter: Optional[object] = None,
    ):
        super().__init__(model)
        self.config = config
        self._matcher = _LinearMatcher()
        self._target_layers: List[str] = []
        self._hook_handles: Dict[str, Any] = {}
        self._collected_layers: List[str] = []
        self._logger = get_logger()

    def support_distributed(self) -> bool:
        """激活值采集支持分布式：每 rank 采集自己分到的层，写入本地上下文。"""
        return True

    def pre_run(self) -> None:
        ctx = get_current_context()
        if ctx is None:
            raise UnexpectedError("No context is working.")

    def preprocess(self, request: BatchProcessRequest) -> None:
        all_layers = self._matcher.get_target_layers(request.module, request.name)
        self._target_layers = self._matcher.filter_layers_by_patterns(all_layers, self.config.patterns)
        self._logger.debug(
            "ActivationCollector preprocess: %d target layers for %s",
            len(self._target_layers),
            request.name,
        )
        if not self._target_layers:
            self._logger.warning(
                "No target layers found matching patterns %s for %s. Please check the patterns and model structure.",
                self.config.patterns,
                request.name,
            )
        for sub_name, sub_module in request.module.named_modules(prefix=request.name):
            if sub_name not in self._target_layers:
                continue
            bound_hook = functools.partial(self._capture_hook, layer_name=sub_name)
            handle = sub_module.register_forward_hook(bound_hook)
            self._hook_handles[sub_name] = handle

    def postprocess(self, request: BatchProcessRequest) -> None:
        """移除本请求注册的 hook 句柄（激活已由 hook 即时写入上下文）。"""
        keys_to_remove = [k for k in self._hook_handles if k == request.name or k.startswith(request.name + ".")]
        for k in keys_to_remove:
            handle = self._hook_handles.pop(k, None)
            if handle is not None:
                handle.remove()

    def post_run(self) -> None:
        self._logger.info(
            "ActivationCollector post_run: %d layers collected into context (state_key=%s).",
            len(self._collected_layers),
            self.config.state_key,
        )
        self._log_tier_distribution()
        if not self._collected_layers:
            self._logger.warning(
                "No activations collected. This may be caused by empty calibration data "
                "or incompatible patterns with the model structure."
            )

    def _log_tier_distribution(self) -> None:
        """输出本 rank 的三级分布汇总（验收举证：每层激活落在 device/memory/disk）。

        进程内读取 state 的路由表汇总；失败尽力而为，不影响验收主流程。
        日志含 "collected" 关键词，被验收脚本摘要捕获。
        """
        try:
            ctx = get_current_context()
            if ctx is None:
                return
            tiers: Dict[str, int] = {}
            total_bytes = 0
            for layer_name in self._collected_layers:
                store = ctx[layer_name].state  # pylint: disable=unsubscriptable-object
                entry = getattr(store, "_index", {}).get(self.config.state_key)
                if entry is None:
                    continue
                tier, size = entry[0], entry[1]
                tiers[tier] = tiers.get(tier, 0) + 1
                total_bytes += size
            dist_str = ", ".join(f"{t}={c}" for t, c in sorted(tiers.items())) or "none"
            self._logger.info(
                "ActivationCollector tier distribution: %d layers collected, tiers=[%s], total=%.1fMB.",
                len(self._collected_layers),
                dist_str,
                total_bytes / 1024 / 1024,
            )
        except Exception:  # pylint: disable=broad-except
            pass

    def get_collected_layers(self) -> List[str]:
        """返回已采集激活的层名列表（供测试/验收使用）。"""
        return list(self._collected_layers)

    def _capture_hook(self, module: nn.Module, inputs: Any, output: Any, layer_name: str) -> None:
        """前向 hook：捕获模块输出并**即时写入上下文**（存入即托管）。

        容量耗尽时 ctx 记账抛 ``ContextCapacityError``，经 torch hook 机制
        传播中断 forward（验收 s4/s8 的预期异常路径）。
        """
        if isinstance(output, (tuple, list)):
            act = output[0]
        else:
            act = output
        if self.config.detach and torch is not None and hasattr(act, "detach"):
            act = act.detach()
        ctx = get_current_context()
        if ctx is None:
            raise UnexpectedError("No context is working.")
        ctx[layer_name].state[self.config.state_key] = act  # pylint: disable=unsubscriptable-object
        if layer_name not in self._collected_layers:
            self._collected_layers.append(layer_name)
        # debug 通道举证记录（--debug 运行结束时经 DebugInfoPersistence 落盘
        # debug_info.json/safetensors）：每层记录 shape/dtype/nbytes/所在 tier，
        # 直接证明激活进入上下文及三级下放层级。仅 rank0 生效（DebugTieredStore
        # 守卫）；记录为 KB 级非张量，不影响容量场景的 205 触发语义。
        # 尽力而为：举证信息失败不阻断采集主流程。
        try:
            self._write_debug_record(ctx, layer_name, act)
        except Exception:  # pylint: disable=broad-except
            pass

    def _write_debug_record(self, ctx, layer_name: str, act: Any) -> None:
        """向 debug 通道写入单层采集举证记录（tier/shape/dtype/nbytes/rank）。"""
        store = ctx[layer_name].state  # pylint: disable=unsubscriptable-object
        entry = getattr(store, "_index", {}).get(self.config.state_key)
        tier = entry[0] if entry else "unknown"
        rank = 0
        try:
            import torch.distributed as dist

            if dist.is_initialized():
                rank = dist.get_rank()
        except Exception:  # pylint: disable=broad-except
            pass
        record: Dict[str, Any] = {
            "shape": list(act.shape) if hasattr(act, "shape") else None,
            "dtype": str(act.dtype) if hasattr(act, "dtype") else type(act).__name__,
            "nbytes": int(act.nbytes) if hasattr(act, "nbytes") else 0,
            "tier": tier,
            "rank": rank,
        }
        ctx[layer_name].debug[f"{self.config.state_key}.collect_info"] = record
