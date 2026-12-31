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
    "mxfp8_per_channel_sym",
    "WrapperIR",
    "HookIR",
    "AutoFakeQuantLinear",
    "AutoFakeQuantActivation",
    "AutoFakeQuantDynamicCache",
    "FakeQuantDynamicCache",
    "FakeQuantCacheINT8PerChannel",
    "FakeQuantCacheFP8PerChannel",
    "FakeQuantCacheFP4PerChannel",
    "W8A8StaticFakeQuantLinear",
    "W8A16StaticPerChannelFakeQuantLinear",
    "W8A16StaticPerGroupFakeQuantLinear",
    "W8A16PerChannelNegOffsetFakeQuantLinear",
    "W8A8DynamicPerChannelFakeQuantLinear",
    "W8A8MXDynamicPerBlockFakeQuantLinear",
    "W4A4MXDynamicPerBlockFakeQuantLinear",
    "W4A4MXDynamicDualScaleFakeQuantLinear",
    "W2A8VptqFakeQuantLinear",
    "W4A4MXPRQuantLinear",
    "PRQuantInputWrapper",
    "W4A8MXDynamicPerBlockFakeQuantLinear",
    "PackedW4A8MXDynamicPerBlockFakeQuantLinear",
    "W8A8PDMixFakeQuantLinear",
    "W8A8DynamicPerGroupFakeQuantLinear",
    "W4A4DynamicPerChannelFakeQuantLinear",
    "W4A4DynamicPerGroupFakeQuantLinear",
    "W4A8DynamicFakeQuantLinear",
    "W4A8HiFxMXDynamicPerBlockFakeQuantLinear",
    "W4A4Hif4DynamicPerBlockFakeQuantLinear",
    "WFP8AFP8DynamicPerChannelFakeQuantLinear",
    "QuarotOnlineRotationInfo",
    "QuarotOfflineRotationInfo",
    "QuarotOnlineHeadRotationWrapper",
    "QuarotOnlineKroneckerRotationWrapper",
    "QuarotHeadsRotationHookIR",
    "QuarotKroneckerRotationHookIR",
    "QuaRotExtraInfoHookIR",
    "QuaRotExtraInfoWrapperIR",
    "OnlineRotationInfo",
    "OnlineRotationWrapper",
    "OnlineRotationInputHookIR",
    "OnlineRotationOutputHookIR",
    "W16A16sLinear",
    "INT8FakeQuantActivationPerHead",
    "INT8FakeQuantActivationPerChannel",
    "FP8FakeQuantActivationPerHead",
    "FP8FakeQuantActivationPerTensor",
    "FakeQuantActivationPerHead",
    "MXFP8FakeQuantActivationPerChannel",
    "MXFP4FakeQuantActivationPerChannel",
    "FakeQuantActivationPerToken",
    "FakeQuantActivationPerBlock",
    "HIF4FakeQuantActivationPerBlock",
    "HIF4FakeQuantActivationPerChannel",
    "HIF8FakeQuantActivationPerTensor",
    "HIF8FakeQuantActivationPerHead",
    "FlatQuantOnlineWrapper",
    "FlatQuantOnlineHookIR",
    "NonFusionSmoothQuantWrapper",
    "SVDResidualWrapper",
    "SVDResidualHookIR",
    "int8_per_tensor_sym",
    "int8_per_channel_sym",
    "int8_per_channel_asym",
    "int8_per_token_sym",
    "int8_per_group_sym",
    "int8_per_group_asym",
    "int8_per_tensor_asym",
    "int8_per_token_asym",
    "int8_pd_mix_asym",
    "int8_per_channel_asym_neg_offset",
    "int8_per_head_sym",
    "int4_per_tensor_sym",
    "int4_per_channel_sym",
    "int4_per_channel_asym",
    "int4_per_token_sym",
    "int4_per_group_sym",
    "int4_per_group_asym",
    "int4_per_tensor_asym",
    "int4_per_token_asym",
    "mxfp4_per_block_sym",
    "mxfp4_per_channel_sym",
    "mxfp4_dual_scale_sym",
    "mxfp8_per_block_sym",
    "mxfp8_per_token_sym",
    "float_per_tensor_sym",
    "hif4_per_block_sym",
    "hif4_per_channel_sym",
    "hif8_per_tensor_sym",
    "hif8_per_head_sym",
    "fp8_e4m3_per_head_sym",
    "fp8_e4m3_per_token_sym",
    "fp8_e4m3_per_tensor_sym",
    "fp8_e4m3_per_channel_sym",
    "fp4_e2m1_per_token_sym",
    "fp4_e2m1_per_block_sym",
    "fp4_e2m1_per_channel_sym",
    "fp4_e2m1_per_head_sym",
    "PDMixState",
    "int_quantization",
    "fp_quantization",
    "mx_quantization",
]

from .activation import (
    INT8FakeQuantActivationPerChannel,
    INT8FakeQuantActivationPerHead,
    FP8FakeQuantActivationPerHead,
    FP8FakeQuantActivationPerTensor,
    MXFP8FakeQuantActivationPerChannel,
    MXFP4FakeQuantActivationPerChannel,
    FakeQuantActivationPerHead,
    HIF8FakeQuantActivationPerTensor,
    HIF8FakeQuantActivationPerHead,
    FakeQuantActivationPerToken,
    FakeQuantActivationPerBlock,
    HIF4FakeQuantActivationPerBlock,
    HIF4FakeQuantActivationPerChannel,
)
from .api.impl import int_quantization, fp_quantization, mx_quantization
from .attention import FakeQuantCacheINT8PerChannel
from .attention_dynamic import FakeQuantDynamicCache
from .attention_fp8 import FakeQuantCacheFP8PerChannel
from .attention_fp4 import FakeQuantCacheFP4PerChannel

from .auto import AutoFakeQuantLinear, AutoFakeQuantActivation, AutoFakeQuantDynamicCache
from .const import (
    int8_per_tensor_sym,
    int8_per_channel_sym,
    int8_per_token_sym,
    int8_per_group_sym,
    int8_per_group_asym,
    int8_per_tensor_asym,
    int8_per_token_asym,
    int8_per_channel_asym,
    int8_per_head_sym,
    int4_per_tensor_sym,
    int4_per_channel_sym,
    int4_per_channel_asym,
    int4_per_token_sym,
    int4_per_group_sym,
    int4_per_group_asym,
    int4_per_tensor_asym,
    int4_per_token_asym,
    int8_pd_mix_asym,
    int8_per_channel_asym_neg_offset,
    mxfp4_per_block_sym,
    mxfp4_per_channel_sym,
    mxfp4_dual_scale_sym,
    mxfp8_per_block_sym,
    mxfp8_per_token_sym,
    hif4_per_block_sym,
    hif4_per_channel_sym,
    mxfp8_per_channel_sym,
    fp8_e4m3_per_token_sym,
    fp8_e4m3_per_tensor_sym,
    fp8_e4m3_per_channel_sym,
    fp8_e4m3_per_head_sym,
    fp4_e2m1_per_token_sym,
    fp4_e2m1_per_block_sym,
    fp4_e2m1_per_channel_sym,
    fp4_e2m1_per_head_sym,
    float_per_tensor_sym,
    hif8_per_tensor_sym,
    hif8_per_head_sym,
)
from .flatquant import FlatQuantOnlineWrapper, FlatQuantOnlineHookIR
from .non_fusion_smooth_quant_ir import NonFusionSmoothQuantWrapper
from .quarot import (
    QuarotOnlineRotationInfo,
    QuarotOfflineRotationInfo,
    QuarotOnlineHeadRotationWrapper,
    QuarotOnlineKroneckerRotationWrapper,
    QuarotHeadsRotationHookIR,
    QuarotKroneckerRotationHookIR,
    QuaRotExtraInfoHookIR,
    QuaRotExtraInfoWrapperIR,
    OnlineRotationInfo,
    OnlineRotationWrapper,
    OnlineRotationInputHookIR,
    OnlineRotationOutputHookIR,
)
from .w16a16s import W16A16sLinear
from .w4a4_dynamic import W4A4DynamicPerChannelFakeQuantLinear, W4A4DynamicPerGroupFakeQuantLinear
from .w4a4_mx_dynamic import W4A4MXDynamicPerBlockFakeQuantLinear
from .w4a4_mx_dynamic_dualscale import W4A4MXDynamicDualScaleFakeQuantLinear
from .prquant import PRQuantInputWrapper, W4A4MXPRQuantLinear
from .w4a8_dynamic import W4A8DynamicFakeQuantLinear
from .w2a8_vptq import W2A8VptqFakeQuantLinear
from .w4a8_mx_dynamic import (
    PackedW4A8MXDynamicPerBlockFakeQuantLinear,
    W4A8MXDynamicPerBlockFakeQuantLinear,
)
from .w4a8_hifx_mx_dynamic import W4A8HiFxMXDynamicPerBlockFakeQuantLinear
from .w4a4_hif4_dynamic import W4A4Hif4DynamicPerBlockFakeQuantLinear
from .w8a16_neg_offset import W8A16PerChannelNegOffsetFakeQuantLinear
from .w8a16_static import W8A16StaticPerChannelFakeQuantLinear, W8A16StaticPerGroupFakeQuantLinear
from .w8a8_dynamic import W8A8DynamicPerChannelFakeQuantLinear, W8A8DynamicPerGroupFakeQuantLinear
from .w8a8_fp_dynamic import WFP8AFP8DynamicPerChannelFakeQuantLinear
from .w8a8_mx_dynamic import W8A8MXDynamicPerBlockFakeQuantLinear
from .w8a8_pdmix import W8A8PDMixFakeQuantLinear, PDMixState
from .w8a8_static import W8A8StaticFakeQuantLinear
from .wrapper import WrapperIR, HookIR
from .svd_residual import SVDResidualWrapper, SVDResidualHookIR
