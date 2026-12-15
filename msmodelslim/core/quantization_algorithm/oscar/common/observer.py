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

from typing import Dict, Set

import torch


from msmodelslim.utils.exception import SchemaValidateError, UnsupportedError


class ActivationObserver:
    """Collect named [batch, heads, seq, dim] activations up to max_tokens."""

    def __init__(self, required: Set[str], max_tokens: int):
        self.required = required
        self.max_tokens = max_tokens
        self.observed: Dict[str, list[torch.Tensor]] = {name: [] for name in required}
        self.n_tokens = 0

    def __call__(self, **states: torch.Tensor) -> None:
        missing = self.required - set(states)
        if missing:
            raise SchemaValidateError(
                f"OSCAR observer missing activations: {sorted(missing)}",
                action="Please make the adapter forward pass all OscarRotation.required_modules.",
            )
        if not states:
            return
        first = next(iter(states.values()))
        if first.ndim != 4:
            raise UnsupportedError(
                "OSCAR expected [batch, heads, seq, dim] activations.",
                action="Collect activations after RoPE/cache and before quantization.",
            )
        batch, _heads, seq_len, _dim = first.shape
        remaining = self.max_tokens - self.n_tokens
        if remaining <= 0:
            return
        take = min(batch * seq_len, remaining)
        for name in self.required:
            flat = states[name].permute(0, 2, 1, 3).reshape(batch * seq_len, states[name].shape[1], -1)
            self.observed[name].append(flat[:take].detach().to(dtype=torch.float32, device="cpu"))
        self.n_tokens += take

    def finish(self) -> Dict[str, torch.Tensor]:
        return {name: torch.cat(chunks, dim=0) for name, chunks in self.observed.items() if chunks}
