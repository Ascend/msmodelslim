#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
F8 量化张量的数值辅助。

昇腾 NPU 上 ``F8_E4M3/F8_E5M2 -> F32`` 的 inplace cast 会触发
``aclnnInplaceCopy`` 错误(561103)，因此统一走 CPU 转换。
"""

from __future__ import annotations

import torch

_F8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)


def to_float32(t: torch.Tensor) -> torch.Tensor:
    """Cast to float32; F8 dtypes are routed via CPU to avoid an Ascend NPU cast bug."""
    if t.dtype in _F8_DTYPES:
        return t.cpu().to(torch.float32).to(t.device)
    return t.to(torch.float32)
