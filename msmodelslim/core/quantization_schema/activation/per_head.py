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

from ..api import fake_quantize
from ..auto import AutoFakeQuantActivation
from ..qal import QDType, QParam, QScheme, QScope, QStorage


def fake_quantize_per_head(x: torch.Tensor, scheme: QScheme, scale: torch.Tensor) -> torch.Tensor:
    head_last = x.movedim(1, -1)
    channels = head_last.reshape(-1, head_last.shape[-1])
    per_channel = QScheme(scope=QScope.PER_CHANNEL, dtype=scheme.dtype, symmetric=True)
    result = fake_quantize(QStorage(QDType.FLOAT, channels), QParam(per_channel, ext={"scale": scale}))
    return result.value.reshape(head_last.shape).movedim(-1, 1)


class FakeQuantActivationPerHead(AutoFakeQuantActivation):
    """对称 per-head 伪量化/反量化基类。

    输入形状: (batch_size, num_head, seq_len, head_dim)，按第 1 维做 per-head。
    仅需 ext['scale']，忽略 offset。
    """

    def __init__(self, x_q_param: QParam):
        super().__init__()
        self.x_q_scheme = x_q_param.scheme

        scale = (x_q_param.ext or {}).get("scale")
        if scale is None:
            class_name = self.__class__.__name__
            raise SchemaValidateError(
                f"`scale` is needed in ext but is missing for {class_name}", action="Provide a calibrated scale in ext."
            )

        self.input_scale = nn.Parameter(scale, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fake_quantize_per_head(x, self.x_q_scheme, self.input_scale.data)
