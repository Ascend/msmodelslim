# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.

import pytest
import torch

from msmodelslim.core.quantization_schema import (
    AutoFakeQuantActivation,
    MXFP4FakeQuantActivationPerChannel,
    mxfp4_per_channel_sym,
)
from msmodelslim.core.quantization_schema.api import calculate_qparam
from msmodelslim.core.quantization_schema.qal import QDType, QParam, QScope
from msmodelslim.utils.exception import SchemaValidateError


def test_mxfp4_per_channel_quantizes_each_head_and_preserves_zero_channel():
    amax = torch.tensor([4.0, 1.0, 0.0, 2.0])
    params = calculate_qparam(-amax, amax, QDType.MXFP4, QScope.PER_CHANNEL, True)
    module = AutoFakeQuantActivation.create(params)
    assert isinstance(module, MXFP4FakeQuantActivationPerChannel)
    assert module.x_q_scheme == mxfp4_per_channel_sym
    assert torch.isfinite(module.input_scale).all()

    # 使用已知的 E2M1 量化值，避免用相同的 fake_quantize 实现生成期望值。
    x = torch.tensor([[[[4.0, 1.0], [-1.6, 0.32]], [[0.0, -2.0], [0.0, 1.6]]]])
    expected = torch.tensor([[[[4.0, 1.0], [-1.5, 0.375]], [[0.0, -2.0], [0.0, 1.5]]]])
    torch.testing.assert_close(module(x), expected, rtol=0, atol=0)


def test_mxfp4_per_channel_rejects_missing_scale():
    with pytest.raises(SchemaValidateError, match="scale"):
        MXFP4FakeQuantActivationPerChannel(QParam(scheme=mxfp4_per_channel_sym, ext={}))
