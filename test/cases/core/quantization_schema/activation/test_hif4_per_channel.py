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

import pytest
import torch

from msmodelslim.core.quantization_schema import AutoFakeQuantActivation, hif4_per_channel_sym
from msmodelslim.core.quantization_schema.api import calculate_qparam


class TestHIF4FakeQuantActivationPerChannel:
    """检查 FA3 HiF4 静态通道量化的前向数值。"""

    def test_forward_uses_channel_ranges_when_values_reach_half_steps_and_saturation(self):
        """场景：多头 V 含半步值与超出校准范围的值。预期：各通道独立舍入和饱和。"""
        amax = torch.tensor([7.0, 14.0, 28.0, 60.0])
        params = calculate_qparam(-amax, amax, hif4_per_channel_sym.dtype, hif4_per_channel_sym.scope, True)
        activation = AutoFakeQuantActivation.create(params)
        values = torch.tensor([[[[0.5, -1.0], [100.0, -100.0]], [[2.0, -4.0], [100.0, -100.0]]]], dtype=torch.float16)
        expected = torch.tensor([[[[1, -2], [7, -14]], [[4, -8], [28, -56]]]], dtype=torch.float16)
        torch.testing.assert_close(activation(values), expected, rtol=0, atol=0)

    def test_forward_reuses_calibrated_range_when_one_channel_spans_multiple_tokens(self):
        """场景：单通道覆盖多个 token。预期：各 token 共用校准范围并保留输入形状。"""
        amax = torch.tensor([7.0])
        params = calculate_qparam(-amax, amax, hif4_per_channel_sym.dtype, hif4_per_channel_sym.scope, True)
        activation = AutoFakeQuantActivation.create(params)
        values = torch.tensor([-2.75, 100.0]).reshape(1, 1, 2, 1)
        torch.testing.assert_close(activation(values), torch.tensor([-3.0, 7.0]).reshape_as(values))

    @pytest.mark.parametrize("batch_shape", [(), (2, 1)])
    def test_forward_broadcasts_head_feature_scales_when_batch_rank_varies(self, batch_shape):
        """场景：FA3 输入使用不同批次维数。预期：每个头和特征的尺度沿序列和批次广播。"""
        amax = torch.tensor([7.0, 14.0, 28.0, 56.0])
        params = calculate_qparam(
            -amax, torch.zeros_like(amax), hif4_per_channel_sym.dtype, hif4_per_channel_sym.scope, True
        )
        values = torch.full((*batch_shape, 2, 3, 2), 100.0)
        actual = AutoFakeQuantActivation.create(params)(values)
        torch.testing.assert_close(actual, amax.view(2, 1, 2).expand_as(values), rtol=0, atol=0)
