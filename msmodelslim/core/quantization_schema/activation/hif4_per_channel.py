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

from ..api import fake_quantize
from ..auto import AutoFakeQuantActivation
from ..const import hif4_per_channel_sym
from ..qal import QABCRegistry, QDType, QParam, QStorage


@QABCRegistry.multi_register(dispatch_key=[hif4_per_channel_sym], abc_type=AutoFakeQuantActivation)
class HIF4FakeQuantActivationPerChannel(AutoFakeQuantActivation):
    """Apply one static HiF4 scale per (head, feature) to FA3 inputs shaped [..., H, S, D]."""

    def __init__(self, x_q_param: QParam):
        super().__init__()
        self.x_q_scheme = x_q_param.scheme
        self.register_buffer("scale_factor", x_q_param.ext["weight_scale_factor"])
        self.register_buffer("scale_lv2", x_q_param.ext["weight_scale_lv2"])
        self.register_buffer("scale_lv3", x_q_param.ext["weight_scale_lv3"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The FA3 observer flattens H * D. Restore [H, 1, D] to share scales across tokens and batches.
        shape = (x.size(-3), 1, x.size(-1))
        params = QParam(
            self.x_q_scheme,
            ext={
                "weight_scale_factor": self.scale_factor.view(shape),
                "weight_scale_lv2": self.scale_lv2.view(shape),
                "weight_scale_lv3": self.scale_lv3.view(shape),
            },
        )
        return fake_quantize(QStorage(QDType.FLOAT, x.float()), params).value.to(x.dtype)
