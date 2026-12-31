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

from msmodelslim.utils.exception import SchemaValidateError
from msmodelslim.utils.logging import logger_setter

from ..api import fake_quantize
from ..auto import AutoFakeQuantActivation
from ..const import mxfp4_per_channel_sym
from ..qal import QABCRegistry, QDType, QParam, QStorage


@QABCRegistry.multi_register(dispatch_key=[mxfp4_per_channel_sym], abc_type=AutoFakeQuantActivation)
@logger_setter()
class MXFP4FakeQuantActivationPerChannel(AutoFakeQuantActivation):
    """FA V 分支：MXFP4（C4 / 4-bit KV cache）per-channel 静态伪量化。

    输入形状: (batch_size, num_head, seq_len, head_dim)。
    与 ``MXFP8FakeQuantActivationPerChannel`` 的布局一致：把 head 维并入通道，
    每 (head, dim) 一个 E8M0 shared_exp，共 num_head * head_dim 个 scale；元素格式为
    E2M1，因此导出描述里 V 分支写成 ``V_MXFP4_PER_CHANNEL``。

    K 分支保持 per-block 动态（``fa_k`` 的 mxfp4 per_block），只有 V 走这条静态路径，
    即 ``QK_MXFP4_DYNAMIC_V_MXFP4_PER_CHANNEL``（C4）。
    """

    def __init__(self, x_q_param: QParam):
        super().__init__()
        self.x_q_scheme = x_q_param.scheme

        scale = (x_q_param.ext or {}).get("scale")
        if scale is None:
            raise SchemaValidateError(
                f"`scale` is needed in ext but is missing for {self.__class__.__name__}",
                action="Provide a calibrated scale in ext.",
            )

        self.input_scale = nn.Parameter(scale, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, H, S, D) → (B, S, H, D) → (B*S, H*D)，per-channel 沿 H*D
        x_t = x.transpose(-2, -3)
        x_shape_t = x_t.shape
        x_2d = x_t.reshape(-1, x_shape_t[-1] * x_shape_t[-2])
        x_q_param = QParam(scheme=self.x_q_scheme, ext={"scale": self.input_scale.data})
        x_q_dq = fake_quantize(QStorage(QDType.FLOAT, x_2d), x_q_param)
        x_out = x_q_dq.value.reshape(x_shape_t)
        return x_out.transpose(-2, -3)
