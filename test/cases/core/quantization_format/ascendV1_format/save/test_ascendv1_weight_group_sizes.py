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

from unittest.mock import Mock

import pytest
import torch
from torch import nn

import msmodelslim.core.quantization_schema as qir
from msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1 import (
    WEIGHT_GROUP_SIZES_KEY,
    AscendV1Config,
    AscendV1Saver,
)
from msmodelslim.core.quantization_schema.qal import QParam, QScope, QStorage
from msmodelslim.model import IModel


@pytest.mark.parametrize(
    "act_scheme,weight_scheme,label",
    [
        (qir.mxfp4_per_block_sym, qir.mxfp4_per_block_sym, "W4A4_MXFP4"),
        (qir.mxfp8_per_block_sym, qir.mxfp8_per_block_sym, "W8A8_MXFP8"),
        (qir.mxfp8_per_block_sym, qir.mxfp4_per_block_sym, "W4A8_MXFP"),
        (qir.mxfp4_dual_scale_sym, qir.mxfp4_dual_scale_sym, "W4A4_MXFP4_DUALSCALE"),
    ],
)
def test_mx_linear_exports_weight_block_size(tmp_path, act_scheme, weight_scheme, label):
    act_ext = {"axes": -1}
    weight_ext = {"axes": -1, "scale": torch.zeros(2, 8, 1), "offset": torch.zeros(2, 8, 1)}
    if weight_scheme.scope == QScope.DUAL_SCALE:
        act_ext["dual_block_size"] = 256
        weight_ext.update(dual_block_size=256, dual_scale=torch.ones(2, 1, 1))
    module = qir.AutoFakeQuantLinear.create(
        QParam(act_scheme, act_ext),
        QParam(weight_scheme, weight_ext),
        QStorage(weight_scheme.dtype, torch.ones(2, 256)),
    )
    adapter = Mock(spec=IModel, model_path=str(tmp_path))
    saver = AscendV1Saver(nn.Module(), AscendV1Config(save_directory=str(tmp_path)), adapter)
    saver.process_map[type(module)]("proj", module)
    assert saver.json_writer.value_map["proj.weight"] == label
    sizes = saver.json_writer.value_map[WEIGHT_GROUP_SIZES_KEY]
    assert sizes["proj"] == module.group_size == saver.group_size == 32
    assert "proj.group_size" not in saver.json_writer.value_map
