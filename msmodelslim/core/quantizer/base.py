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

from abc import abstractmethod

import torch
from pydantic import BaseModel, Field
from pydantic import validate_call
from torch import nn
from typing_extensions import Self, Optional, Dict, Any, Tuple

from msmodelslim.utils.exception import SpecError
from msmodelslim.core.quantization_schema.qal.qbase import QStorage, QParam, QScheme, QScope, QDType
from msmodelslim.utils.distributed.task_scheduler import DTSMixin
from msmodelslim.utils.distributed.task_scheduler.types import TaskExecutionRecord, TaskSyncContext
from msmodelslim.core.quantization_schema.qal.qregistry import QABCRegistry


class QConfig(BaseModel):
    """描述单个张量（权重或激活）的量化方式。

    说明：
    - `QConfig` 是量化配置的公共组成单元，字段直接内联在所属配置下（如
      `LinearQConfig.qconfig.act` / `qconfig.weight`、AWQ 的 `weight_qconfig`）。
    - `scope` 不是所有张量共享的自由组合项，必须与字段所属的张量角色一致；本类仅说明
      激活和权重的通用粒度，其他张量角色的候选范围由所属处理器配置页补充说明。
    - `dtype`、`scope` 与 `symmetric` 共同组成量化方案（scheme），`method` 在该方案下
      选择参数估计算法；四者与 `ext` 的可用组合由所属量化器或处理器实现决定。

    约束：
    - 激活 `scope` 支持 `per_tensor`（整张量一个尺度）、`per_token`（按 token）、
      `per_channel`（按通道）、`per_block`（按固定块）、`pd_mix`（Prefill/Decode 混合粒度）
      和 `dual_scale`（双尺度）；该组粒度仅适用于激活字段。
    - 权重 `scope` 支持 `per_channel`（按通道）、`per_group`（按分组）、`per_block`（按固定块）、
      `dual_scale`（双尺度）和 `per_channel_neg_offset`（按通道且 offset 取反的部署语义）；
      不支持激活专用的 `per_tensor`、`per_token`、`pd_mix`。
    - 除激活和权重外，其他张量角色可能定义额外粒度；以所属处理器配置页的约束为准。
    - `dtype` 的可选范围取决于张量角色、量化方案和所属量化器实现；例如 `float` 表示不量化，
      此时激活使用 `method=none`，不能按其他整数/浮点量化类型理解。
    - `method` 按张量角色分为两类：激活量化器支持 `minmax`、`histogram`、`none`，其中
      `none` 仅配合 `dtype=float`；权重量化器支持 `minmax`、`mse_round`、`ssz`、`gptq` 等。
    - `symmetric` 与 `ext` 也受 `dtype`、`scope`、`method` 和量化器实现约束；例如非对称量化
      `symmetric=false` 需要实现支持 zero_point，`ext` 只能填写所选 `method` 声明的扩展参数。
    - 上述粒度只是各角色允许的候选范围；最终 `(dtype, scope, symmetric, method)` 组合是否存在，
      仍以所属量化器/处理器的已注册实现为准，未注册的组合会在创建量化器时失败。
    """

    dtype: QDType = Field(
        description="量化数据类型，如 `int8`、`int4`、`mxfp8`、`mxfp4`、`fp8_e4m3`；`float` 表示该张量不量化。"
    )
    scope: QScope = Field(description="量化粒度，即 scale/zero_point 的计算范围。")
    symmetric: bool = Field(
        description="是否对称量化。对称量化只保存 scale；非对称量化额外保存 zero_point，"
        "可用性取决于 `dtype`/`scope` 组合。"
    )
    method: str = Field(
        description="量化参数估计算法。算法按张量类型分属两套量化器：激活量化器支持 `minmax`、`histogram`、"
        "`none`（`none` 仅配合 `float`）；权重量化器支持 `minmax`、`mse_round`、`ssz`、`gptq` 等。"
        "具体可用值取决于 `dtype`、`scope`、`symmetric` 与对应量化器实现。"
    )
    ext: Dict[str, Any] = Field(
        default_factory=dict,
        exclude_if=lambda v: not v,
        description="量化器扩展参数，随 `method` 与量化器实现而定（如 gptq 的 `percdamp`/`group_size`）；"
        "空对象表示无扩展参数。",
    )

    def to_scheme(self):
        return QScheme(QScope(self.scope), QDType(self.dtype), self.symmetric)


@QABCRegistry.register_abc(dispatch_key=Tuple[QScheme, str])
class AutoActQuantizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.sync = False  # 默认不启用同步操作

    @classmethod
    @validate_call(config=dict(arbitrary_types_allowed=True))
    def from_config(cls, config: QConfig) -> Self:
        return QABCRegistry.create(AutoActQuantizer, (config.to_scheme(), config.method), *(config,))

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pass

    @abstractmethod
    def get_q_param(self) -> QParam:
        """
        获取量化参数
        """
        pass

    def support_distributed(self) -> bool:
        """
        判断是否支持分布式

        Returns:
            bool: 是否支持分布式，默认为True
        """
        return True

    def is_data_free(self) -> bool:
        """
        判断是否data free场景

        Returns:
            bool: 是否是否data free场景，默认为False
        """
        return False

    def enable_sync(self):
        """
        启用同步操作
        子类可以重写此方法以实现更复杂的同步逻辑
        """
        self.sync = True

    def finalize_sync(self) -> None:
        """
        校准结束后统一跨 rank 合并统计量并重算量化参数（默认无操作）。

        有校准依赖的激活量化器（如 Histogram）可重写本方法，
        在量化框架的校准收尾阶段统一执行一次跨 rank 同步。

        调用契约（重写方必须遵守，否则会造成集合通信参与不一致而挂死）：

        调用方：
            量化框架的处理器在所有模块的校准收尾路径中统一调用本方法。
        调用时机：
            该模块的校准 forward 全部结束之后、权重量化（quantize）与 deploy 之前；
            每次校准只调用一次。
        是否每个 rank 调用：
            各 rank 均参与校准的模块都会被调用，且按相同的模块遍历顺序调用；
            仅部分 rank 持有的模块（模型分片场景）只在持有它的 rank 上被调用
            （此时 ``sync`` 为 False，实现不得发起集合通信，只做本地收尾计算）。
        是否真正进入集合通信：
            由 ``sync`` 标志决定。该标志只对多卡间共享的模块开启
            （``enable_sync()`` 在判定模块为 shared 时被调用）。
        使用前提：
            各 rank 持有同构的完整模型（DP 语义），因而模块遍历顺序天然一致。
            若将来引入模型分片导致各 rank 的 shared 名字集合不同，重写方必须改为
            按 shared 模块的排序列表遍历，而不能依赖模型自身的遍历顺序。
        幂等性：
            实现方需保证重复调用安全，已合并的统计量不得再次合并。

        违反上述契约的典型后果：部分 rank 进入集合通信、其他 rank 未进入，
        集合通信侧表现为挂死而非报错。
        """
        pass

    def validate_ext_config(self):
        """
        扩展参数校验
        """
        pass


@QABCRegistry.register_abc(dispatch_key=Tuple[QScheme, str])
class AutoWeightQuantizer(nn.Module, DTSMixin):
    def __init__(self):
        super().__init__()
        self.sync = False  # 默认不启用同步操作

    def distributed_sync(self, record: TaskExecutionRecord, sync_ctx: TaskSyncContext) -> None:
        """默认分布式同步：触发 forward 在各 rank 独立重算（仅 data-free 量化器适用）。"""
        if not self.is_data_free():
            raise SpecError(
                "distributed_sync with None input requires a data-free weight quantizer. "
                "Non-data-free quantizers require calibration data.",
                action="distributed_sync with None is only supported for data-free quantizers. "
                "Non-data-free quantizers must provide calibration data via the normal forward path.",
            )
        with torch.no_grad():
            _ = self.forward(None)

    @classmethod
    @validate_call(config=dict(arbitrary_types_allowed=True))
    def from_config(cls, config: QConfig) -> Self:
        return QABCRegistry.create(AutoWeightQuantizer, (config.to_scheme(), config.method), *(config,))

    @abstractmethod
    def init_weight(self, weight: QStorage, bias: Optional[torch.Tensor] = None) -> None:
        """
        初始化权重Tensor

        Args:
            bias: 偏移
            weight: 权重

        Returns:
            None
        """

        pass

    @abstractmethod
    def forward(self, x: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        对权重进行量化和反量化

        Args:
            x: 激活值

        Returns:
            torch.Tensor: 量化然后反量化后的激活值，与init_weight所提供的权重shape/dtype相同
        """

        pass

    @abstractmethod
    def get_q_storage(self) -> QStorage:
        """
        获取量化后的权重
        """
        pass

    @abstractmethod
    def get_q_param(self) -> QParam:
        """
        获取量化参数
        """
        pass

    def support_distributed(self) -> bool:
        """
        判断是否支持分布式

        Returns:
            bool: 是否支持分布式，默认为True
        """
        return True

    def is_data_free(self) -> bool:
        """
        判断是否data free场景

        Returns:
            bool: 是否是否data free场景，默认为True
        """
        return True

    def enable_sync(self):
        """
        启用同步操作
        子类可以重写此方法以实现更复杂的同步逻辑
        """
        self.sync = True

    def finalize_calibration(self) -> bool:
        """
        校准 forward 结束后由 Processor 统一调用，执行跨 rank 统计量合并等收尾动作。

        默认实现适用于 data-free 量化器（无校准阶段，直接返回 True）；
        有校准依赖的量化器应重写本方法完成收尾。

        调用契约：重写方在本方法内完成收尾后，Processor 会在 deploy 之前统一驱动一次
        权重量化（``get_q_storage``）；该量化只需本地权重与本地已就绪的校准状态即可
        完成，不得依赖其他 rank 的额外输入。

        Returns:
            bool: 是否已具备量化所需校准状态；False 表示应跳过该模块量化
        """
        return True

    def is_calibration_ready(self) -> bool:
        """
        是否具备量化所需校准状态；data-free 量化器无需校准，默认视为就绪。

        Returns:
            bool: True 表示可正常生成量化参数，False 表示应回退 float 权重
        """
        return True

    def validate_ext_config(self):
        """
        扩展参数校验
        """
        pass
