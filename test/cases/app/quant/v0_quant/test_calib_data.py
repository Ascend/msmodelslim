#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
Copyright (c) 2026 Huawei Technologies Co., Ltd.
msmodelslim is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:
         http://license.coscl.org.cn/MulanPSL2
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.

Unit tests for modelslim_v0 calib_data helpers.
"""

from msmodelslim.app.quant.v0_quant.calib_data import (
    normalize_calib_data_for_calibrator,
    vlm_dict_to_calibrator_args,
)


def test_normalize_passthrough_lists():
    data = [[1, 2, 3]]
    assert normalize_calib_data_for_calibrator(data) == data


def test_normalize_converts_dicts():
    out = normalize_calib_data_for_calibrator([{"input_ids": 7, "attention_mask": 8}])
    assert out[0][0] == 7
    assert out[0][1] == 8
    assert len(out[0]) == 12


def test_vlm_dict_to_calibrator_args_defaults():
    args = vlm_dict_to_calibrator_args({})
    assert args[11] == 0
    assert args[0] is None
