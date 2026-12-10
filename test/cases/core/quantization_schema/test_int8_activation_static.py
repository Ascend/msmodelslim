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

import unittest
from unittest.mock import MagicMock, patch

import torch

from test.cases.core.quantization_schema.test_activation_static import BaseActivationTestMixin
from msmodelslim.core.quantization_schema.activation import (
    INT8FakeQuantActivationPerChannel,
    INT8FakeQuantActivationPerHead,
)
from msmodelslim.core.quantization_schema.auto import AutoFakeQuantActivation
from msmodelslim.core.quantization_schema.const import int8_per_channel_sym, int8_per_head_sym
from msmodelslim.core.quantization_schema.qal import QDType, QParam, QScope


class TestINT8FakeQuantActivationPerHead(BaseActivationTestMixin, unittest.TestCase):
    """测试 INT8FakeQuantActivationPerHead 类"""

    module_class = INT8FakeQuantActivationPerHead
    scheme_const = int8_per_head_sym
    fake_quantize_path = "msmodelslim.core.quantization_schema.activation.per_head.fake_quantize"
    expected_dtype = QDType.INT8


class TestINT8FakeQuantActivationPerChannel(unittest.TestCase):
    """FA V 分支 INT8 per-channel 静态激活量化。"""

    def setUp(self):
        self.scale = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float32)
        self.q_param = QParam(scheme=int8_per_channel_sym, ext={"scale": self.scale})

    def test_create_dispatches_to_per_channel_ir(self):
        module = AutoFakeQuantActivation.create(self.q_param)

        self.assertIsInstance(module, INT8FakeQuantActivationPerChannel)
        self.assertEqual(module.x_q_scheme, int8_per_channel_sym)
        self.assertIsInstance(module.input_scale, torch.nn.Parameter)
        self.assertFalse(module.input_scale.requires_grad)
        self.assertTrue(torch.equal(module.input_scale.data, self.scale))

    def test_init_raises_when_scale_is_missing(self):
        with self.assertRaisesRegex(ValueError, "`scale` is needed"):
            INT8FakeQuantActivationPerChannel(QParam(scheme=int8_per_channel_sym, ext={}))

    def test_forward_quantizes_head_dim_as_channel_axis(self):
        module = INT8FakeQuantActivationPerChannel(self.q_param)
        x = torch.randn(2, 4, 3, 16)
        expected = x.transpose(-2, -3).reshape(-1, 64)
        fake_result = MagicMock()
        fake_result.value = expected.clone()

        with patch(
            "msmodelslim.core.quantization_schema.activation.int8_per_head.fake_quantize", return_value=fake_result
        ) as mock_fq:
            output = module(x)

        self.assertEqual(output.shape, x.shape)
        called_storage, called_q_param = mock_fq.call_args.args
        self.assertEqual(called_storage.value.shape, (6, 64))
        self.assertTrue(torch.equal(called_storage.value, expected))
        self.assertEqual(called_q_param.scheme, int8_per_channel_sym)
        self.assertEqual(called_q_param.scheme.scope, QScope.PER_CHANNEL)
        self.assertTrue(torch.equal(called_q_param.ext["scale"], self.scale))


if __name__ == '__main__':
    unittest.main()
