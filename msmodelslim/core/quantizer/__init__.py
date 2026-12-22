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

__all__ = [
    "ActPerTokenMinmax",
    "ActPerTensorMinmax",
    "ActPDMixMinmax",
    "WeightPerChannelMinmax",
    "WeightPerChannelSsz",
    "WeightPerChannelSszPlus",
    "ActPerTensorHistogram",
    "MXWeightPerBlockMinmax",
    "MXActPerBlockMinmax",
    "WeightPerChannelGPTQ",
    "ActPerTensorNone",
    "WeightPerChannelHQQ",
    "WeightFouroverSixQuantizer",
    "MXWeightDualScaleMinmax",
    "MXActDualScaleMinmax",
    "MXWeightPerBlockMseRound",
    "MXWeightPerBlockCeilX",
    "HiFxWeightPerBlockSweep",
]

from .impl.histogram import ActPerTensorHistogram
from .impl.minmax import (
    ActPerTokenMinmax,
    ActPerTensorMinmax,
    WeightPerChannelMinmax,
    ActPDMixMinmax,
    MXActPerBlockMinmax,
    MXWeightPerBlockMinmax,
)
from .impl.ssz import WeightPerChannelSsz
from .impl.ssz_plus import WeightPerChannelSszPlus
from .impl.gptq import WeightPerChannelGPTQ
from .impl.hqq import WeightPerChannelHQQ
from .impl.none import ActPerTensorNone
from .impl.dualscale import MXWeightDualScaleMinmax, MXActDualScaleMinmax
from .impl.mse_round import MXWeightPerBlockMseRound
from .impl.fouroversix import WeightFouroverSixQuantizer
from .impl.ceil_x import MXWeightPerBlockCeilX
from .impl.hif4_sweep import HiFxWeightPerBlockSweep
