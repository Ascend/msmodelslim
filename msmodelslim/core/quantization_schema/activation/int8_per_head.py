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

import torch
from torch import nn

from msmodelslim.utils.logging import logger_setter

from ..api import fake_quantize
from ..auto import AutoFakeQuantActivation
from ..const import int8_per_channel_sym, int8_per_head_sym
from ..qal import QABCRegistry, QDType, QParam, QStorage
from .per_head import FakeQuantActivationPerHead


@QABCRegistry.multi_register(dispatch_key=[int8_per_head_sym], abc_type=AutoFakeQuantActivation)
@logger_setter()
class INT8FakeQuantActivationPerHead(FakeQuantActivationPerHead):
    """对称 per-head 伪量化/反量化。

    输入形状: (batch_size, num_head, seq_len, head_dim)，按第 1 维做 per-head。
    仅需 ext['scale']，忽略 offset。
    """

    # 所有实现已在基类中提供
    pass


@QABCRegistry.multi_register(dispatch_key=[int8_per_channel_sym], abc_type=AutoFakeQuantActivation)
@logger_setter()
class INT8FakeQuantActivationPerChannel(AutoFakeQuantActivation):
    """FA V 分支：INT8 per-channel 对称静态伪量化。"""

    def __init__(self, x_q_param: QParam):
        super().__init__()
        self.x_q_scheme = x_q_param.scheme
        scale = x_q_param.ext.get("scale")
        if scale is None:
            raise ValueError(f"`scale` is needed in ext but is missing for {self.__class__.__name__}")
        self.input_scale = nn.Parameter(scale, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_t = x.transpose(-2, -3)
        x_shape_t = x_t.shape
        x_2d = x_t.reshape(-1, x_shape_t[-1] * x_shape_t[-2])
        x_q_param = QParam(scheme=self.x_q_scheme, ext={"scale": self.input_scale.data})
        x_q_dq = fake_quantize(QStorage(QDType.FLOAT, x_2d), x_q_param)
        x_out = x_q_dq.value.reshape(x_shape_t)
        return x_out.transpose(-2, -3)
