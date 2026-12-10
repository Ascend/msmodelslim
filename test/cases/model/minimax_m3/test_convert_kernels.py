# -*- coding: UTF-8 -*-

"""Numerical tests for MiniMax-M3.1 compressed-tensors dequant kernels."""

import torch

from msmodelslim.model.minimax_m3.convert import mxfp8_ct, nvfp4_ct


_E2M1_LUT = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def _legacy_mxfp8_dequant(weight, scale_inv, block_size=32):
    out_features, in_features = weight.shape
    blocks = in_features // block_size
    exponent = scale_inv.to(torch.int16).to(torch.float32) - 127
    return (
        (weight.to(torch.float32).reshape(out_features, blocks, block_size) * torch.exp2(exponent).unsqueeze(-1))
        .reshape(out_features, in_features)
        .to(torch.bfloat16)
    )


def _legacy_nvfp4_dequant(weight_packed, scale, global_scale, group_size=16):
    low = (weight_packed & 0x0F).to(torch.long)
    high = ((weight_packed >> 4) & 0x0F).to(torch.long)
    expanded = torch.empty(weight_packed.shape[0], weight_packed.shape[1] * 2, dtype=torch.long)
    expanded[:, 0::2] = low
    expanded[:, 1::2] = high
    sign = (expanded & 0x8) != 0
    value = _E2M1_LUT[expanded & 0x7]
    value = torch.where(sign, -value, value)
    out_features, in_features = value.shape
    blocks = in_features // group_size
    scaled = value.reshape(out_features, blocks, group_size)
    scaled = scaled * scale.to(torch.float32).unsqueeze(-1)
    scaled = scaled * (1.0 / global_scale.to(torch.float32).reshape(-1)[0])
    return scaled.reshape(out_features, in_features).to(torch.bfloat16)


def test_mxfp8_weight_dequant_matches_reference():
    weight = torch.linspace(-6.0, 6.0, 8 * 64).reshape(8, 64).to(torch.float8_e4m3fn)
    scale_inv = torch.tensor([[127, 128]] * 8, dtype=torch.uint8)

    actual = mxfp8_ct.weight_dequant(weight, scale_inv, block_size=32).to(torch.bfloat16)
    expected = _legacy_mxfp8_dequant(weight, scale_inv, block_size=32)

    assert torch.equal(actual, expected)


def test_nvfp4_weight_dequant_matches_reference():
    packed = (torch.arange(8 * 32).remainder(256)).to(torch.uint8).reshape(8, 32)
    scale = torch.linspace(0.05, 0.2, 8 * 4).reshape(8, 4).to(torch.float8_e4m3fn)
    global_scale = torch.tensor([0.5], dtype=torch.float32)

    actual = nvfp4_ct.weight_dequant(packed, scale, global_scale, group_size=16)
    expected = _legacy_nvfp4_dequant(packed, scale, global_scale, group_size=16)

    assert torch.equal(actual, expected)
